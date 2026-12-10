"""Writes p0/ p1/ p2/ (run.py with PART filled in + kernel-metadata.json); push each with `kaggle kernels push -p pN`."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NPARTS = 3
src = open(os.path.join(HERE, "run.py"), encoding="utf-8").read()
assert "PART, NPARTS = 0, 3" in src
for k in range(NPARTS):
    d = os.path.join(HERE, f"p{k}")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "run.py"), "w", encoding="utf-8", newline="\n").write(src.replace("PART, NPARTS = 0, 3", f"PART, NPARTS = {k}, {NPARTS}"))
    json.dump({"id": f"nitayke/modesty-oi3-label-p{k}", "title": f"modesty-oi3-label-p{k}", "code_file": "run.py",
               "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
               "enable_internet": True, "dataset_sources": [], "competition_sources": [],
               "kernel_sources": ["nitayke/modesty-oi-fetch3", "nitayke/modesty-teacher-ft7"]},
              open(os.path.join(d, "kernel-metadata.json"), "w", newline="\n"), indent=2)
    print("wrote", d)
