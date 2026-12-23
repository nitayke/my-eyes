"""Kaggle TPU job (v5e-8, 8 chips): student f27, the long ("patient") distillation. f24 saw 0.5M views in 75 minutes; here ml/train_tpu.py shows the same
network tens of millions of views, all labeled online by the average of the teachers, half of them blends of two images that are never seen twice.
Why: the student fits the real phone regions but memorizes them (ml/fit_gap.py); its gap to the teachers is generalization, not size.
Rows, sampling weights and augmentation as in f24 (the code of branch fast-data, dataset modesty-f27-inputs), plus 45k Open Images photos that a short
training could not use (f8); images that may show a minor are out.
The TPU hours (20 a week) are separate from the GPU hours. `kaggle kernels push -t` is the backstop, train_tpu.py stops by itself.
"""
import glob
import json
import os
import resource
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

# ---- run config (edited per push) ----
# name, weight in the average of the logits, weight for t_casual and t_reveal (ft8 learned the old level 3)
TEACHERS = [("ft8", 1, 1), ("ft10", 1, 2), ("ft11", 1, 2)]
BASE = dict(
    minutes=9,             # training time from the start of the trainer, compilation included; sets the number of steps
    min_steps=0,           # fewer steps than this in the time budget = too slow, stop
    bs=128,                # views per chip and step (x8 chips)
    lr=0.002, backbone_lr_mult=0.5, wd=0.02, ema=0.999, warm=400,
    mix=0.5, mix_off=0.12,  # share of blended samples; none in the last part
    phone_share=0.3,       # share of real phone regions (7% by the weights)
    saves=2,
    feat=0.0,              # weight of the loss on the teachers' pooled features
    init="imagenet",       # or a checkpoint of the attached datasets
)
RUNS = [dict(name="trial")]  # one after the other in this session; each overrides BASE and writes /kaggle/working/<name>
T_START = time.time()


def log(*a):
    print(f"[{(time.time() - T_START) / 60:6.1f} min]", *a, flush=True)


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise SystemExit(f"missing input file: {name}")
    return hits[0]


def sh(c):
    p = subprocess.run(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.stdout.strip()


def works(code):
    return subprocess.run([sys.executable, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


cpus = len(os.sched_getaffinity(0))
log("config:", json.dumps(dict(teachers=TEACHERS, base=BASE, runs=RUNS)), "| cpus", cpus)
for mod in ("timm", "transformers"):
    if not works(f"import {mod}"):
        log(f"installing {mod}:", sh(f"{sys.executable} -m pip install -q {mod} 2>&1 | tail -2"))
if not works("import torch_xla"):
    log("installing torch_xla:", sh(f"{sys.executable} -m pip install -q 'torch==2.8.0' 'torchvision==0.23.0' 'torch_xla[tpu]==2.8.0' 2>&1 | tail -3"))
log(sh("pip list 2>/dev/null | grep -i -E '^(torch|timm|transformers|libtpu)'").replace("\n", " | "))
log(sh("grep -E 'MemTotal|MemAvailable' /proc/meminfo; df -h /tmp /kaggle/working /dev/shm | cat"))
log("env names:", sorted(k for k in os.environ if any(t in k for t in ("TPU", "XLA", "PJRT"))))  # names only
if shutil.disk_usage("/dev/shm").total < 40e9:  # the waiting batches of ~170 image workers live there
    log("more shared memory:", sh("mount -o remount,size=60% /dev/shm; df -h /dev/shm | tail -1"))
resource.setrlimit(resource.RLIMIT_NOFILE, (resource.getrlimit(resource.RLIMIT_NOFILE)[1],) * 2)  # every tensor of every waiting batch is an open file
log("teacher config in the cache:", works("from transformers import SiglipVisionConfig as C; C.from_pretrained('google/siglip-base-patch16-224')"),
    "| ImageNet weights:", works("import timm; timm.create_model('mobilenetv4_conv_small', pretrained=True)"))  # once, not by 8 processes at the same time

app, root, oi_tmp = "/kaggle/working/app", "/tmp/root", "/kaggle/tmp"
for d in (app, root, oi_tmp):
    os.makedirs(d, exist_ok=True)
inp = os.path.dirname(find("f16_pack.shard"))
for f in ("dataset.py", "levels.py", "exp0_eval.py"):
    shutil.copy(os.path.join(inp, f), app)
shutil.copy(find("train_student_f27.py"), f"{app}/train_student.py")
shutil.copy(find("train_tpu.py"), app)


def unpack(job):
    src, dst = job
    with tarfile.open(src) as tf:
        tf.extractall(dst)
    return os.path.basename(src)


jobs = [(s, root) for s in glob.glob("/kaggle/input/**/*.shard", recursive=True)]
jobs += [(t, oi_tmp) for t in glob.glob("/kaggle/input/**/oi*_*.tar", recursive=True)]
with ThreadPoolExecutor(12) as ex:
    done = list(ex.map(unpack, jobs))
log(f"unpacked {len(done)} archives")

rows = json.load(open(find("soft_labels_ft10.json"), encoding="utf-8"))  # its soft labels only steer the sampler: the teachers score every view online
f16 = {r["path"] for r in json.load(open(os.path.join(inp, "pack.json"), encoding="utf-8"))}
for r in rows:
    if r["path"] in f16:
        r["sample_w"] = 1.0
have, base_n = {r["path"] for r in rows}, len(rows)
extra = sorted(glob.glob("/kaggle/input/**/soft_labels_oi[34]_p*.json", recursive=True))  # 45k more photos (31k dressed women, 10k men), child gate done
extra += glob.glob("/kaggle/input/**/soft_labels_oi5.json", recursive=True)  # and those of ml/kaggle_oi_fetch5, when attached
for f in extra:
    for r in json.load(open(f, encoding="utf-8")):
        if r["path"] not in have:
            have.add(r["path"])
            rows.append(r)
log(f"{base_n} rows of f24 + {len(rows) - base_n} more Open Images photos from {[os.path.basename(f) for f in extra]}")
if len(rows) - base_n < 40000:
    raise SystemExit("the extra photos' labels are missing")
os.chdir(root)
n = len(rows)
rows = [r for r in rows if os.path.exists(r["path"])]
if len(rows) < max(260000, 0.98 * n):
    raise SystemExit(f"only {len(rows)} of {n} images are here")
gone = set(json.load(open(find("zone_labels.json"), encoding="utf-8"))["drop"])
minor = set(json.load(open(find("ft10_extra.json"), encoding="utf-8"))["drop"])  # guide v6: may show a minor
k = sum(r["path"] in minor for r in rows)
rows = [r for r in rows if r["path"] not in gone and r["path"] not in minor]
log(f"{len(rows)} rows of {n}; {k} images that may show a minor are out; {sum('/phone_train/' in r['path'] for r in rows)} real phone regions")
if k < 200:
    raise SystemExit("the drop list did not match the student's paths")
json.dump(rows, open("/tmp/labels.json", "w", encoding="utf-8"))
json.dump([os.path.basename(p) for p in json.load(open(find("ft8_extra.json"), encoding="utf-8")).get("boost", {})], open("/tmp/boost_ids.json", "w"))

ck = glob.glob("/kaggle/input/**/ft_last.pt", recursive=True)
names = [t[0] for t in TEACHERS]
teachers = [t for m in names for t in ck if t.endswith((f"teacher-{m}/ft_last.pt", f"/{m}/ft_last.pt"))]
log("teachers:", teachers)
if len(teachers) != len(names):
    raise SystemExit(f"expected the checkpoints of {names}, found {ck}")

env = dict(os.environ, PYTHONPATH=app, OUTPUTS="zones", PJRT_DEVICE="TPU", PYTHONUNBUFFERED="1")
for v in ("TPU_PROCESS_ADDRESSES", "CLOUD_TPU_TASK_ID"):  # Kaggle sets them for one process; with one process per chip they get in the way
    env.pop(v, None)
status = {}
for run in RUNS:
    c = dict(BASE, **run)
    t0, out = time.time(), f"/kaggle/working/{c['name']}"
    os.makedirs(out, exist_ok=True)
    args = [sys.executable, f"{app}/train_tpu.py", "--labels", "/tmp/labels.json", "--test-json", find("test_public.json"), "--out", out,
            "--teacher", ",".join(teachers), "--teacher-w", ",".join(f"{w}:{w3}" for _, w, w3 in TEACHERS),
            "--init", c["init"] if c["init"] == "imagenet" else find(c["init"]),
            "--boost-ids", "/tmp/boost_ids.json", "--workers", str(max(4, cpus // 8 - 2))]
    for name in ("minutes", "min_steps", "bs", "lr", "backbone_lr_mult", "wd", "ema", "warm", "mix", "mix_off", "phone_share", "saves", "feat"):
        args += ["--" + name.replace("_", "-"), str(c[name])]
    log(f"run {c['name']}:", " ".join(args))
    with open(f"{out}/run.log", "w", encoding="utf-8") as f:
        p = subprocess.Popen(args, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            f.write(line)
            f.flush()
            print(line, end="", flush=True)
        p.wait()
    ok = os.path.exists(f"{out}/log.json")  # not the exit code: the processes leave the hard way (train_tpu.py)
    status[c["name"]] = dict(c, exit=p.returncode, finished=ok, took=round((time.time() - t0) / 60, 1))
    log(f"run {c['name']} ended, exit code {p.returncode}, finished: {ok}")
    json.dump(status, open("/kaggle/working/kernel_status.json", "w"), indent=1)
    subprocess.run("pkill -9 -f train_tpu.py", shell=True)  # nothing of this run may hold the chips when the next one starts
    time.sleep(10)
shutil.rmtree(app, ignore_errors=True)
if not all(v["finished"] for v in status.values()):
    raise SystemExit("not every training finished")
