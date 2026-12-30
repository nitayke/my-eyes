"""Writes the free Kaggle job `modesty-f36-lists` into ml/kaggle_f36_lists/job (never into git: it holds the lists).    python ml/kaggle_f36_lists/make.py NAME=FILE ...
Needs drop.json, minors.json, drop34.json, drop36.json, more34.json and test.npz (d64 and d256 of the locked test pictures)."""
import base64, io, json, os, sys, zipfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from levels import ZONES  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for v in sys.argv[1:]:
        n, f = v.split("=", 1)
        z.write(f, n)
    assert set(z.namelist()) == {"drop.json", "minors.json", "drop34.json", "drop36.json", "more34.json", "test.npz"}, z.namelist()
s = open(f"{HERE}/template.py", encoding="utf-8").read().replace("__ZONES__", repr(list(ZONES))).replace("__FILES__", repr(base64.b85encode(b.getvalue()).decode()))
compile(s, "run.py", "exec")
os.makedirs(f"{HERE}/job", exist_ok=True)
open(f"{HERE}/job/run.py", "w", encoding="utf-8", newline="\n").write(s)
n = "modesty-f36-lists"
json.dump(dict(id=f"nitayke/{n}", title=n, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, dataset_sources=[], competition_sources=[],
               kernel_sources=[f"nitayke/modesty-{a}-p{k}" for a, c in (("women", 5), ("women-teach", 5), ("draw", 4)) for k in range(c)]), open(f"{HERE}/job/kernel-metadata.json", "w", newline="\n"), indent=1)
print("run.py", len(s) // 1000, "KB")
