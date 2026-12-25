"""Writes run.py (kernel modesty-commons-art2) from template.py, the shared parts of ml/kaggle_oi_fetch8/template.py, the code of ml/ that they need and the last layer of a phone model.

    ml/.venv/Scripts/python ml/kaggle_commons_art/make.py ml/out/f30/f30g.pt
    cd ml/kaggle_commons_art && kaggle kernels push -p . -t 10800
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
    for f in ("train_student.py", "dataset.py", "levels.py", "exp0_eval.py", "phone_look.py"):
        z.write(os.path.join(HERE, "..", f), f)
sd = torch.load(sys.argv[1], map_location="cpu")
sd = sd.get("model", sd)
h = io.BytesIO()
np.savez_compressed(h, w=sd["head.3.weight"][:6].float().numpy(), b=sd["head.3.bias"][:6].float().numpy())
old = open(f"{HERE}/../kaggle_oi_fetch8/template.py", encoding="utf-8").read()


def cut(a, z):
    assert old.count(a) == 1 and (not z or old.count(z) == 1), (a, z)
    return old[old.index(a):old.index(z) if z else None]


teacher = cut("# 4. the teacher on the suspicious ones", "")
for a, z in (('group="drawn"', 'group="art"'), ("tall=[0, 0, 0]", "tall=[1, 1, 0]")):
    assert teacher.count(a) == 1, a
    teacher = teacher.replace(a, z)
s = open(f"{HERE}/template.py", encoding="utf-8").read()
for k, v in (("__SETUP__", cut('for mod in ("timm", "transformers"):', "class Gate:")), ("__SIGNATURE__", cut("def signature(im):", "# 1. which photos")), ("__TEACHER__", teacher),
             ("__CODE__", repr(base64.b85encode(b.getvalue()).decode())), ("__LAST__", repr(base64.b85encode(h.getvalue()).decode()))):
    assert s.count(k) == 1, k
    s = s.replace(k, v)
compile(s, "run.py", "exec")
open(f"{HERE}/run.py", "w", encoding="utf-8", newline="\n").write(s)
meta = dict(id="nitayke/modesty-commons-art2", title="modesty-commons-art2", code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
            dataset_sources=["nitayke/modesty-f31-inputs", "nitayke/modesty-f27-inputs"], competition_sources=[], kernel_sources=[f"nitayke/modesty-teacher-{n}" for n in ("ft8", "ft10", "ft12")])
open(f"{HERE}/kernel-metadata.json", "w", encoding="utf-8", newline="\n").write(json.dumps(meta, indent=2) + "\n")
print("wrote run.py,", len(s) // 1000, "KB")
