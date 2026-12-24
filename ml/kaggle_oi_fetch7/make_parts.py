"""Writes the folders p0..p3 (kernels modesty-oi-fetch7-p0..p3) from run.py; only PART differs."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(f"{HERE}/run.py", encoding="utf-8").read()
for part in range(4):
    d = f"{HERE}/p{part}"
    os.makedirs(d, exist_ok=True)
    assert src.count("PART, NPARTS = 0, 4") == 1
    open(f"{d}/run.py", "w", encoding="utf-8", newline="\n").write(src.replace("PART, NPARTS = 0, 4", f"PART, NPARTS = {part}, 4"))
    slug = f"modesty-oi-fetch7-p{part}"
    meta = dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False,
                enable_internet=True, dataset_sources=[], competition_sources=[],
                kernel_sources=[f"nitayke/modesty-oi-fetch{k}" for k in ("", 2, 3, 4, "5-p0", "5-p1", "5-p2", "5-p3", "6-p0", "6-p1", "6-p2", "6-p3")])
    open(f"{d}/kernel-metadata.json", "w", encoding="utf-8", newline="\n").write(json.dumps(meta, indent=2) + "\n")
print("wrote p0..p3")
