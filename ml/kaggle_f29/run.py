"""Kaggle T4 x2 job: two trainings side by side, one per GPU, with the trainer of the TPU run (ml/train_tpu.py --plain) and all its rows, incl. the
photos of ml/kaggle_oi_fetch5. Question: does it help the student to learn the teachers' representation (--feat) too, not only their 15 answers?
Judge with ml/teacher_distance.py on the locked test (f24 83.0, f24p 77.3 on phone regions), not by the feed test. Everything else is equal: start from f24,
no blending (f26: no gain in a short training), 30% real phone regions, the average of three teachers scores every view."""
import glob
import json
import os
import resource
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# ---- run config (edited per push) ----
WALL_MIN = 84  # minutes from the start of the kernel to the end of the trainings
TEACHERS = [("ft8", 1, 1), ("ft10", 1, 2), ("ft11", 1, 2)]  # name, weight in the average of the logits, weight for t_casual and t_reveal
BASE = dict(min_steps=1200, bs=128, lr=0.001, backbone_lr_mult=0.3, wd=0.0001, ema=0.998, warm=200, mix=0.0, mix_off=0.12, phone_share=0.3, saves=2, log_every=50,
            init="f24_best_ema.pt")
RUNS = [dict(name="base", feat=0.0), dict(name="feat", feat=10.0)]  # one per GPU, at the same time; at weight 22 the two losses pull equally hard on f24's features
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
log(sh("pip list 2>/dev/null | grep -i -E '^(torch|timm|transformers|libtpu)'").replace("\n", " | "))
log(sh("grep -E 'MemTotal|MemAvailable' /proc/meminfo; df -h /tmp /kaggle/working /dev/shm | cat"))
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

status, lock = {}, threading.Lock()


def train(gpu, run):
    c = dict(BASE, **run)
    out = f"/kaggle/working/{c['name']}"
    os.makedirs(out, exist_ok=True)
    c["minutes"] = round(WALL_MIN - (time.time() - T_START) / 60 - 1.5, 1)
    args = [sys.executable, f"{app}/train_tpu.py", "--plain", "--labels", "/tmp/labels.json", "--test-json", find("test_public.json"), "--out", out,
            "--teacher", ",".join(teachers), "--teacher-w", ",".join(f"{w}:{w3}" for _, w, w3 in TEACHERS), "--init", find(c["init"]),
            "--boost-ids", "/tmp/boost_ids.json", "--workers", str(max(2, cpus // 2)), "--grace", "3"]
    for name in ("minutes", "min_steps", "bs", "lr", "backbone_lr_mult", "wd", "ema", "warm", "mix", "mix_off", "phone_share", "saves", "log_every", "feat"):
        args += ["--" + name.replace("_", "-"), str(c[name])]
    log(f"run {c['name']} on GPU {gpu}:", " ".join(args))
    env = dict(os.environ, PYTHONPATH=app, OUTPUTS="zones", PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES=str(gpu))
    with open(f"{out}/run.log", "w", encoding="utf-8") as f:
        p = subprocess.Popen(args, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            f.write(line)
            f.flush()
            print(f"{c['name']} | {line}", end="", flush=True)
        p.wait()
    ok = os.path.exists(f"{out}/log.json")
    log(f"run {c['name']} ended, exit code {p.returncode}, finished: {ok}")
    with lock:
        status[c["name"]] = dict(c, exit=p.returncode, finished=ok)
        json.dump(status, open("/kaggle/working/kernel_status.json", "w"), indent=1)


threads = [threading.Thread(target=train, args=(k, r)) for k, r in enumerate(RUNS)]
for t in threads:
    t.start()
for t in threads:
    t.join()
shutil.rmtree(app, ignore_errors=True)
if len(status) < len(RUNS) or not all(v["finished"] for v in status.values()):
    raise SystemExit("not every training finished")
