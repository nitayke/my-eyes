"""Kaggle T4 x2 job: student f28, the GPU version of the long distillation (ml/kaggle_f27 is the TPU version): same rows, same average of teachers,
image mixing, but train_student.py --fast-data does the work (branch fast-data, dataset modesty-f27-inputs). A short probe measures the speed first and
sets the number of epochs that fit in `wall_min`; every other input is as in f27."""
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
CONFIG = dict(
    run_name="f28_mv4s_mix_3teachers",
    wall_min=84,            # minutes from the start of the kernel to the end of the training; sets the number of epochs
    min_epochs=8,           # fewer epochs of 60,000 views than this = the fast path does not help, stop to save the quota
    lr=0.001, backbone_lr_mult=0.1,
    mix=0.5,                # share of blended samples; the last ~12% of the epochs are clean
    # name, weight in the average of the logits, weight for t_casual and t_reveal (ft8 learned the old level 3)
    teachers=[("ft8", 1, 1), ("ft10", 1, 2), ("ft11", 1, 2)],
    init="f24_best_ema.pt",
    phone_share=0.2,        # share of real phone regions among the samples (7% by the weights)
)
VIEWS, PROBE_VIEWS = 60000, 12000  # per epoch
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
log("config:", json.dumps(CONFIG), "| cpus", cpus)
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
names = [t[0] for t in CONFIG["teachers"]]
teachers = [t for m in names for t in ck if t.endswith((f"teacher-{m}/ft_last.pt", f"/{m}/ft_last.pt"))]
log("teachers:", teachers)
if len(teachers) != len(names):
    raise SystemExit(f"expected the checkpoints of {names}, found {ck}")

# share of the real phone regions, through the per-row weight train_student.py reads
sys.path.insert(0, app)
os.environ["OUTPUTS"] = "zones"
import train_student as ts  # noqa: E402

w = ts.sample_weights(rows, "/tmp/boost_ids.json", 3.0)
phone = ["/phone_train/" in r["path"] for r in rows]
goal = CONFIG["phone_share"] / (1 - CONFIG["phone_share"]) * sum(v for v, p in zip(w, phone) if not p)
lo, hi = 0.0, 1000.0
for _ in range(50):
    k = (lo + hi) / 2
    lo, hi = (k, hi) if sum(max(v, k) for v, p in zip(w, phone) if p) < goal else (lo, k)
for r, v, p in zip(rows, w, phone):
    if p:
        r["sample_w"] = max(v, hi)
json.dump(rows, open("/tmp/labels.json", "w", encoding="utf-8"))
log(f"{sum(phone)} real phone regions, weight {hi:.2f} = {CONFIG['phone_share']:.0%} of the samples")

out = "/kaggle/working/out"
os.makedirs(out, exist_ok=True)
env = dict(os.environ, PYTHONPATH=app, OUTPUTS="zones", PYTHONUNBUFFERED="1")


def command(epochs, views, folder, extra=()):
    off = max(1, round(0.12 * epochs))
    return [sys.executable, f"{app}/train_student.py", "--arch", "mv4s", "--epochs", str(epochs), "--bs", "96", "--workers", "4",
            "--lr", str(CONFIG["lr"]), "--backbone-lr-mult", str(CONFIG["backbone_lr_mult"]), "--max-per-epoch", str(views), "--soft-weight", "1.0", "--ema", "0.998",
            "--teacher", ",".join(teachers), "--teacher-w", ",".join(f"{x}:{y}" for _, x, y in CONFIG["teachers"]), "--labels", "/tmp/labels.json",
            "--test-json", find("test_public.json"), "--out", folder, "--online-crops-only", "--teacher-all", "--boost-ids", "/tmp/boost_ids.json", "--boost", "3.0",
            "--init", find(CONFIG["init"]), "--fast-data", "--mix", str(CONFIG["mix"]), "--mix-off", str(off), "--eval-every", "4", *extra]


os.makedirs("/tmp/probe", exist_ok=True)
p = subprocess.run(command(2, PROBE_VIEWS, "/tmp/probe", ("--stop-epoch", "1")), cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1500)
print(p.stdout[-5000:], flush=True)
lines = [json.loads(x) for x in p.stdout.splitlines() if x.startswith('{"epoch"')]
if p.returncode or not lines:
    raise SystemExit(f"probe failed, exit code {p.returncode}")
sec = lines[0]["train_sec"] * VIEWS / PROBE_VIEWS * 0.95  # the probe pays for the start of the workers
ev = lines[0]["sec"] - lines[0]["train_sec"]
left = CONFIG["wall_min"] * 60 - (time.time() - T_START) - 60
epochs = int(left / (sec + ev / 4))
log(f"probe: {PROBE_VIEWS / lines[0]['train_sec']:.0f} views per s (f26: 98), waiting for data {lines[0]['data_wait']} of {lines[0]['train_sec']} s, scoring {ev} s -> {epochs} epochs")
if epochs < CONFIG["min_epochs"]:
    raise SystemExit("too slow, stopping to save the quota")
args = command(epochs, VIEWS, out)
log("running:", " ".join(args))
why = []


def watchdog(proc):
    while proc.poll() is None:
        time.sleep(20)
        if time.time() - T_START > (CONFIG["wall_min"] + 8) * 60:
            why.append("time limit")
            proc.kill()


with open(f"{out}/run.log", "w", encoding="utf-8") as f:
    p = subprocess.Popen(args, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    threading.Thread(target=watchdog, args=(p,), daemon=True).start()
    for line in p.stdout:
        f.write(line)
        f.flush()
        print(line, end="", flush=True)
    p.wait()
log(f"trainer ended, exit code {p.returncode}, watchdog {why}")
json.dump(dict(CONFIG, epochs=epochs, exit=p.returncode, watchdog=why, minutes=(time.time() - T_START) / 60), open("/kaggle/working/kernel_status.json", "w"))
shutil.rmtree(app, ignore_errors=True)
if p.returncode:
    raise SystemExit("the training did not finish")
