"""Kaggle T4 x2: the long distillation (ml/train_long.py; written by ml/kaggle_long/make.py, do not edit)."""
import base64
import glob
import io
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

RUN = __RUN__
CODE = __CODE__
TEACHERS = [t.split("=") for t in RUN.pop("teachers", "ft8=1:1,ft10=1:2,ft11=1:2,ft12=1:2,ft13=1:2").split(",")]  # name=weight:weight of casual and reveal; a name can be a mean of weights (ml/merge_teachers.py)
T0 = time.time()


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def sh(c):
    return subprocess.run(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout.strip()


for mod in ("timm", "transformers"):
    if subprocess.run([sys.executable, "-c", f"import {mod}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        say(f"installing {mod}", sh(f"{sys.executable} -m pip install -q {mod} 2>&1 | tail -2"))
say(sh("nvidia-smi -L; nproc; grep -E 'MemTotal|MemAvailable' /proc/meminfo; df -h /tmp /kaggle/working /dev/shm | cat; pip list 2>/dev/null | grep -i -E '^(torch|timm|transformers) '"))
app, packs = "/tmp/app", "/tmp/packs"
os.makedirs(packs, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b85decode(CODE))).extractall(app)


def one(name):
    """`name` = the end of a path below /kaggle/input."""
    hits = [f for f in glob.glob(f"/kaggle/input/**/{os.path.basename(name)}", recursive=True) if f.endswith("/" + name)]
    if not hits:
        raise SystemExit(f"missing {name}")
    return hits[0]


def teacher(n):
    if n.endswith(".pt"):  # merged before (dataset modesty-teachers-v9)
        return one(n)
    if "+" in n or n.startswith("lp"):
        sys.path.insert(0, app)
        import merge_teachers as mt
        say("one network:", n)
        return mt.build(n, lambda v: mt.public(v, one("probe_heads.pt")) if v.startswith("lp") else mt.load(teacher(v)), f"/tmp/merged/{n.replace('*', 'x').replace('+', '_')}/ft_last.pt")
    hits = [f for f in glob.glob("/kaggle/input/**/ft_last.pt", recursive=True) if f.endswith((f"teacher-{n}/ft_last.pt", f"/{n}/ft_last.pt"))]
    if len(hits) != 1:
        raise SystemExit(f"teacher {n}: {hits}")
    return hits[0]


want, only = RUN.pop("packs", "base").split(","), [p for p in RUN.pop("exam_rows", "").split(",") if p]  # only: packs to measure with, never trained on
rows, measure = [one(f"rows_{p}.json") for p in want], [one(f"rows_{p}.json") for p in only]
files = [f for r, p in zip(rows + measure, want + only) for f in sorted(glob.glob(f"{os.path.dirname(r)}/{p}_*.bin"))]
size = sum(os.path.getsize(f) for f in files)
room = shutil.disk_usage("/tmp").free
say(f"{len(files)} files, {size / 1e9:.1f} GB; free in /tmp {room / 1e9:.0f} GB")
if room > size + 8e9:
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda f: shutil.copyfile(f, f"{packs}/{os.path.basename(f)}"), files))
else:  # read them where they are
    for f in files:
        os.symlink(f, f"{packs}/{os.path.basename(f)}")
say("the images are in place")
name = RUN.pop("name")
out = f"/kaggle/working/{name}"
init = RUN.pop("init", "f29f_last_ema.pt")
if RUN.pop("probe", 0):  # which gradients stop being finite, and with which settings
    p = subprocess.run([sys.executable, f"{app}/probe.py", rows[0], packs, one("f30b.pt")], env=dict(os.environ, OUTPUTS="zones", LETTERBOX="stretch", PYTHONUNBUFFERED="1"))
    say("probe exit", p.returncode)
cmd = [sys.executable, f"{app}/train_long.py", "--rows", ",".join(rows), "--packs", packs, "--out", out, "--init", init if init == "imagenet" else one(init),
       "--teacher", ",".join(teacher(n) for n, _ in TEACHERS), "--teacher-w", ",".join(w for _, w in TEACHERS), "--fonts", os.path.dirname(one("inter_medium.ttf")), "--boost-ids", one("boost_ids.json"), "--tmp", "/tmp"]
if measure:
    cmd += ["--exam-rows", ",".join(measure)]
if "exam_only" in RUN:
    RUN["exam_only"] = ",".join(one(f) for f in RUN["exam_only"].split(","))
for k in ("drop", "state", "more", "strong_heads"):  # files of a dataset or of an earlier job
    if RUN.get(k):
        RUN[k] = ",".join(one(f) for f in RUN[k].split(","))
shape = str(RUN.pop("shape", 99))  # 1 = the photo fills the whole input, as the teachers see it (train_student.fit)
for k, v in dict(dict(workers=4), **RUN).items():
    cmd += ["--" + k.replace("_", "-"), str(v)]
say(" ".join(cmd))
env = dict(os.environ, OUTPUTS="zones", LETTERBOX="stretch", CANVAS_SHAPE=shape, PYTHONUNBUFFERED="1", PYTHONHASHSEED="0", TOKENIZERS_PARALLELISM="false")
p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    if "Loading weights" not in line:
        print(line, end="", flush=True)
say("exit", p.wait(), sorted(os.listdir(out)) if os.path.isdir(out) else "nothing was written")
sys.exit(p.returncode)
