"""Writes the folders p0..p3 (kernels modesty-app-screens-p0..p3) from template.py: the app's finder (compiled PhotoRegions.kt) and the photo-cell map are put inside the script.

    python ml/kaggle_app_screens/make_parts.py && cd ml/kaggle_app_screens/p0 && kaggle kernels push -p . -t 36000
"""
import base64
import glob
import io
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.environ.get("MAIN", "C:/Users/user/Desktop/projects/my-eyes")
sys.path.insert(0, f"{MAIN}/apps/android-spike/tools")
import photo_regions  # noqa: E402

classes, _ = photo_regions._classes()  # compiles the current PhotoRegions.kt if it changed
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{classes}/**/*.class", recursive=True):
        z.write(p, os.path.relpath(p, classes).replace("\\", "/"))
cells = open(f"{MAIN}/ml/out/cellmap_ph2b_d4/best.pt", "rb").read()
skip = sorted({os.path.basename(json.loads(l)["file"]).split(".")[0] for l in open(f"{MAIN}/ml/out/gemini_cells_mv/labels_checked.jsonl", encoding="utf-8")})
s = open(f"{HERE}/template.py", encoding="utf-8").read()
for k, v in (("__CLASSES__", repr(base64.b85encode(b.getvalue()).decode())), ("__CELLS__", repr(base64.b85encode(cells).decode())), ("__SKIP__", repr(skip))):
    assert s.count(k) == 1, (k, s.count(k))
    s = s.replace(k, v)
for part in range(4):
    d = f"{HERE}/p{part}"
    os.makedirs(d, exist_ok=True)
    assert s.count("PART, NPARTS = 0, 4") == 1
    open(f"{d}/run.py", "w", encoding="utf-8", newline="\n").write(s.replace("PART, NPARTS = 0, 4", f"PART, NPARTS = {part}, 4"))
    slug = f"modesty-app-screens-p{part}"
    json.dump(dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
                   dataset_sources=[], competition_sources=[], kernel_sources=[]), open(f"{d}/kernel-metadata.json", "w", newline="\n"), indent=2)
print(f"p0..p3: {len(s) // 1000} KB each, {len(skip)} test screens are skipped")
