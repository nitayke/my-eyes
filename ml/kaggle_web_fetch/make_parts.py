"""Writes the jobs of ml/kaggle_web_fetch from template.py: the code of ml/ that they need and the last layer of a phone model of f31's trunk.

    ml/.venv/Scripts/python ml/kaggle_web_fetch/make_parts.py ml/out/f31/k35g.pt probe      # 14 themes x 320 pictures of one file, the teacher scores all: folder probe, kernel modesty-web-probe
    ml/.venv/Scripts/python ml/kaggle_web_fetch/make_parts.py ml/out/f31/k35g.pt 4      # four parts p0-p3 of about seven hours, kernels modesty-web-p0 ..
    ml/.venv/Scripts/python ml/kaggle_push.py 21600 ml/kaggle_web_fetch/probe
"""
import base64
import io
import json
import os
import sys
import zipfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("train_student.py", "dataset.py", "levels.py", "exp0_eval.py", "phone_look.py", "merge_teachers.py"):
        z.write(os.path.join(HERE, "..", f), f)
    z.write(os.path.join(HERE, "themes.py"), "themes.py")
sd = torch.load(sys.argv[1], map_location="cpu")
sd = sd.get("model", sd)
h = io.BytesIO()
np.savez_compressed(h, w=sd["head.3.weight"][:6].float().numpy(), b=sd["head.3.bias"][:6].float().numpy())
src = open(f"{HERE}/template.py", encoding="utf-8").read()
for k, v in (("__CODE__", repr(base64.b85encode(b.getvalue()).decode())), ("__LAST__", repr(base64.b85encode(h.getvalue()).decode()))):
    assert src.count(k) == 1, k
    src = src.replace(k, v)
if sys.argv[2] == "probe":
    jobs = {"probe": (99, [77], {"each": 320}, {"each": 1.0}, 10 ** 6, 40, 90), "check": (98, [77], {"each": 14}, {"each": 1.0}, 64, 4, 30)}  # check = the same in a few minutes, to see that it runs to the end
else:  # what the probe of 27 Dec 2026 showed: the phone model is farthest from the teachers on clothes, swimwear and sport
    want = dict(swim=18000, underwear=18000, sport=18000, gowns=12000, fashion=18000, beauty=12000, modest=12000, men=6000, people=8000, drawn=4000, things=6000, youtube=5000, faces=6000, web=6000)
    all_ = {n: 1.0 for n in ("swim", "underwear", "sport", "gowns", "fashion", "beauty")}
    jobs = {f"p{k}": (k, list(range(k * 6, k * 6 + 6)), want, {**all_, "each": .4}, 15000, 12, 420) for k in range(int(sys.argv[2]))}
for d, part in jobs.items():
    os.makedirs(f"{HERE}/{d}", exist_ok=True)
    s = src.replace("__PART__", repr(part))
    compile(s, "run.py", "exec")
    open(f"{HERE}/{d}/run.py", "w", encoding="utf-8", newline="\n").write(s)
    slug = f"modesty-web-{d}"
    meta = dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
                dataset_sources=["nitayke/modesty-f31-inputs", "nitayke/modesty-f31-state"], competition_sources=[], kernel_sources=[f"nitayke/modesty-teacher-{n}" for n in ("ft8", "ft10", "ft12", "ft14")])
    open(f"{HERE}/{d}/kernel-metadata.json", "w", encoding="utf-8", newline="\n").write(json.dumps(meta, indent=2) + "\n")
print("wrote", list(jobs), len(s) // 1000, "KB each")
