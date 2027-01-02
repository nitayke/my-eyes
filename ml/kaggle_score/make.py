"""Writes the free Kaggle GPU job of ml/kaggle_score.    python ml/kaggle_score/make.py"""
import base64
import io
import json
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("train_student.py", "phone_look.py", "dataset.py", "levels.py", "exp0_eval.py"):
        z.write(os.path.join(HERE, "..", f), f)
PLAN = (["f37n.pt", "f39m.pt", "f39c_m.pt"], [f"women{k}" for k in range(5)] + ["soc0", "oi8", "base", "mis"] + [f"things{k}" for k in range(4)], 420)
s = open(f"{HERE}/template.py", encoding="utf-8").read().replace("__CODE__", repr(base64.b85encode(b.getvalue()).decode())).replace("__PLAN__", repr(PLAN))
compile(s, "run.py", "exec")
d, slug = f"{HERE}/job", "modesty-score-packs"
os.makedirs(d, exist_ok=True)
open(f"{d}/run.py", "w", encoding="utf-8", newline="\n").write(s)
json.dump(dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=True, machine_shape="NvidiaTeslaT4", enable_tpu=False, enable_internet=True,
               dataset_sources=[f"nitayke/modesty-{v}" for v in ("f37-state", "teachers-v9", "f39-try", "f39-lists2")], competition_sources=[],
               kernel_sources=[f"nitayke/modesty-{v}" for v in [f"women-p{k}" for k in range(5)] + [f"things-p{k}" for k in range(4)] + ["social", "clean-oi", "clean-base"]]), open(f"{d}/kernel-metadata.json", "w"), indent=1)
