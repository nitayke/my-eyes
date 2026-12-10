"""Writes part folders for one fetch: run.py with PART / NPARTS / PREFIX filled in + kernel-metadata.json.

    ml/.venv/Scripts/python ml/kaggle_oi3_label/make_parts.py [oi3|oi4] [NPARTS]
Folders: p0.. for oi3 (kernels modesty-oi3-label-pK), oi4_p0.. for oi4. Push each with `kaggle kernels push -p <dir>`.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NL = chr(10)
prefix = sys.argv[1] if len(sys.argv) > 1 else "oi3"
nparts = int(sys.argv[2]) if len(sys.argv) > 2 else 3
fetch = {"oi3": "modesty-oi-fetch3", "oi4": "modesty-oi-fetch4"}[prefix]
src = open(os.path.join(HERE, "run.py"), encoding="utf-8").read()
assert "PART, NPARTS = 0, 3" in src and 'PREFIX = "oi3"' in src
for k in range(nparts):
    d = os.path.join(HERE, f"p{k}" if prefix == "oi3" else f"{prefix}_p{k}")
    os.makedirs(d, exist_ok=True)
    code = src.replace("PART, NPARTS = 0, 3", f"PART, NPARTS = {k}, {nparts}").replace('PREFIX = "oi3"', f'PREFIX = "{prefix}"')
    open(os.path.join(d, "run.py"), "w", encoding="utf-8", newline=NL).write(code)
    json.dump({"id": f"nitayke/modesty-{prefix}-label-p{k}", "title": f"modesty-{prefix}-label-p{k}", "code_file": "run.py",
               "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
               "enable_internet": True, "dataset_sources": [], "competition_sources": [],
               "kernel_sources": [f"nitayke/{fetch}", "nitayke/modesty-teacher-ft7"]},
              open(os.path.join(d, "kernel-metadata.json"), "w", newline=NL), indent=2)
    print("wrote", d)
