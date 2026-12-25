"""Writes p0 and p1 (kernels modesty-oi-fetch8-p0, -p1) from template.py, with the code of ml/ that they need and the last layer of a phone model.

    ml/.venv/Scripts/python ml/kaggle_oi_fetch8/make_parts.py ml/out/f30/f30g.pt
    cd ml/kaggle_oi_fetch8/p0 && kaggle kernels push -p . -t 21600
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
PARTS = 2
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("train_student.py", "dataset.py", "levels.py", "exp0_eval.py", "phone_look.py"):
        z.write(os.path.join(HERE, "..", f), f)
sd = torch.load(sys.argv[1], map_location="cpu")
sd = sd.get("model", sd)
h = io.BytesIO()
np.savez_compressed(h, w=sd["head.3.weight"][:6].float().numpy(), b=sd["head.3.bias"][:6].float().numpy())
src = open(f"{HERE}/template.py", encoding="utf-8").read()
for k, v in (("__CODE__", repr(base64.b85encode(b.getvalue()).decode())), ("__LAST__", repr(base64.b85encode(h.getvalue()).decode()))):
    assert src.count(k) == 1, k
    src = src.replace(k, v)
for part in range(PARTS):
    d = f"{HERE}/p{part}"
    os.makedirs(d, exist_ok=True)
    s = src.replace("__PART__", f"{part}, {PARTS}")
    compile(s, "run.py", "exec")
    open(f"{d}/run.py", "w", encoding="utf-8", newline="\n").write(s)
    slug = f"modesty-oi-fetch8-p{part}"
    meta = dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
                dataset_sources=["nitayke/modesty-f31-inputs"], competition_sources=[],
                kernel_sources=[f"nitayke/modesty-oi-fetch{k}" for k in ("", 2, 3, 4, "5-p0", "5-p1", "5-p2", "5-p3", "6-p0", "6-p1", "6-p2", "6-p3", "7-p0", "7-p1", "7-p2", "7-p3")]
                + [f"nitayke/modesty-teacher-{n}" for n in ("ft8", "ft10", "ft12")])
    open(f"{d}/kernel-metadata.json", "w", encoding="utf-8", newline="\n").write(json.dumps(meta, indent=2) + "\n")
print("wrote", PARTS, "parts,", len(s) // 1000, "KB each")
