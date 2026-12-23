"""Kaggle CPU job (no quota): runs ml/train_tpu.py through PyTorch/XLA on one CPU "device" (two stop on a 10 s limit of the CPU backend), to find code errors without waiting in the TPU queue.
Random images, random labels, teachers with random weights: nothing here is a real result. Look for: both runs finish, `compiled` stops growing."""
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import time

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def sh(c):
    p = subprocess.run(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.stdout.strip()


log("python", sys.version.split()[0], "cpus", os.cpu_count())
log(sh(f"{sys.executable} -m pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -2"))
log(sh(f"{sys.executable} -m pip install -q torch_xla==2.8.0 timm transformers 2>&1 | tail -2"))
log(sh(f"{sys.executable} -m pip uninstall -q -y torchaudio 2>&1 | tail -1"))  # the image's build does not fit torch 2.8, and transformers imports it
log(sh("pip list 2>/dev/null | grep -i -E '^(torch|timm|transformers)'").replace("\n", " | "))
find = lambda n: glob.glob(f"/kaggle/input/**/{n}", recursive=True)[0]  # noqa: E731
app, root = "/kaggle/working/app", "/tmp/root"
os.makedirs(app, exist_ok=True)
os.makedirs(f"{root}/ml/data/phone_train", exist_ok=True)
os.makedirs(f"{root}/ml/data/oi", exist_ok=True)
inp = os.path.dirname(find("f16_pack.shard"))
for f in ("dataset.py", "levels.py", "exp0_eval.py"):
    shutil.copy(os.path.join(inp, f), app)
shutil.copy(find("train_student_f27.py"), f"{app}/train_student.py")
shutil.copy(find("train_tpu.py"), app)
MAKE = """
import json, os, sys, random
import numpy as np, torch
from PIL import Image
sys.path.insert(0, sys.argv[1]); os.environ["OUTPUTS"] = "zones"
import train_student as ts
rng = np.random.default_rng(0); rows = []
for i in range(160):
    p = f"ml/data/{'phone_train' if i % 3 == 0 else 'oi'}/{i}.jpg"
    w, h = int(rng.integers(120, 320)), int(rng.integers(120, 320))
    Image.fromarray(rng.integers(0, 255, (12, 12, 3), dtype=np.uint8)).resize((w, h), Image.BICUBIC).save(p)
    r = dict(path=p, trusted=i % 4 == 0)
    for t in ts.TARGETS: r[t] = int(rng.integers(0, 2)) if i % 4 == 0 else None; r["soft_" + t] = float(rng.random())
    rows.append(r)
json.dump(rows, open("/tmp/labels.json", "w"))
json.dump([dict(path=r["path"], part=p, t_woman=i % 2, t_reveal=i % 2, t_nude=i % 2, t_casual=i % 2, t_manpart=i % 2) for p in ("dev", "test") for i, r in enumerate(rows[:8])], open("/tmp/test.json", "w"))
from transformers import SiglipVisionConfig, SiglipVisionModel
class T(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.enc = SiglipVisionModel(SiglipVisionConfig.from_pretrained("google/siglip-base-patch16-224")); s.head = torch.nn.Linear(768, len(ts.TARGETS))
for k in (1, 2): torch.manual_seed(k); torch.save(T().state_dict(), f"/tmp/t{k}.pt")
print("test data ready")
"""
open("/tmp/make.py", "w").write(MAKE)
log(sh(f"cd {root} && {sys.executable} /tmp/make.py {app} 2>&1 | tail -3"))
env = dict(os.environ, PYTHONPATH=app, OUTPUTS="zones", PJRT_DEVICE="CPU", CPU_NUM_DEVICES="1", PYTHONUNBUFFERED="1")
for name, extra in (("feat", "--steps 24 --init imagenet --feat 1"), ("budget", f"--minutes 6 --min-steps 1 --init {find('f24_best_ema.pt')}")):
    out = f"/kaggle/working/{name}"
    os.makedirs(out, exist_ok=True)
    c = (f"cd {root} && timeout 700 {sys.executable} {app}/train_tpu.py --labels /tmp/labels.json --test-json /tmp/test.json --teacher /tmp/t1.pt,/tmp/t2.pt --teacher-w 1:1,1:2 "
         f"--out {out} --bs 8 --workers 1 --warm 8 --saves 2 --log-every 4 --phone-share 0.3 --wd 0.02 {extra} 2>&1 | grep -v Warning | cut -c1-400 | tail -45")
    log(f"run {name}")
    print(subprocess.run(c, shell=True, env=env, stdout=subprocess.PIPE, text=True).stdout, flush=True)
    log("finished:", os.path.exists(f"{out}/log.json"), sorted(os.listdir(out)))
shutil.rmtree(app, ignore_errors=True)
