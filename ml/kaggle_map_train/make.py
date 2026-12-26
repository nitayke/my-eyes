"""Writes the jobs of the long map training (ml/cellmap_big.py): check/ (free CPU, the small screens of ml/kaggle_map_data/*_check, a few minutes) and full/ (two T4s, ~1.7 hours).

    ml/.venv/Scripts/python ml/kaggle_map_train/make.py
    ml/.venv/Scripts/python ml/kaggle_push.py 3600 ml/kaggle_map_train/check        # then 10800 ml/kaggle_map_train/full
"""
import base64
import io
import json
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("cellmap.py", "cellmap_teacher.py", "cellmap_big.py"):
        z.write(os.path.join(HERE, "..", f), f)
    z.write(os.path.join(HERE, "..", "out/map_inputs/emoji.webp"), "emoji.webp")  # 640 small emojis: ml/emoji_regions.py get, then a sheet of 32 x 20
RUN = '''"""Written by ml/kaggle_map_train/make.py: the stages of ml/cellmap_big.py, two at a time on two cards."""
import base64
import io
import subprocess
import sys
import zipfile

zipfile.ZipFile(io.BytesIO(base64.b85decode(CODE))).extractall("/tmp/code")
if subprocess.run([sys.executable, "-c", "import timm"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"])
for stage in STAGES:
    ps = [subprocess.Popen([sys.executable, "-u", "/tmp/code/cellmap_big.py", *j.split()]) for j in stage]
    bad = [p.wait() for p in ps]
    if any(bad):
        raise SystemExit(f"{stage} ended with {bad}")
print("all done")
'''
JOBS = {
    "check": ([["prep --cap 260"], ["teach med --gpu 0 --views 48 --bs 8", "teach conv --gpu 1 --views 24 --bs 4"], ["study a --gpu 0 --views 128 --bs 16", "study b --gpu 1 --views 128 --bs 16"]], False, ("web-check", "apps-check")),
    "full": ([["prep --cap 36000"], ["teach med --gpu 0 --views 220000 --bs 24", "teach conv --gpu 1 --views 64000 --bs 16"], ["study a --gpu 0 --views 1600000 --bs 64", "study b --gpu 1 --views 1600000 --bs 64"]], True, ("web", "apps0", "apps1")),
}
for d, (stages, gpu, src) in JOBS.items():
    os.makedirs(f"{HERE}/{d}", exist_ok=True)
    s = RUN.replace("CODE)", "CODE)").replace("import base64\n", f"import base64\n", 1)
    s = s.replace("zipfile.ZipFile(", f"CODE = {base64.b85encode(b.getvalue()).decode()!r}\nSTAGES = {stages!r}\nzipfile.ZipFile(", 1)
    compile(s, "run.py", "exec")
    open(f"{HERE}/{d}/run.py", "w", encoding="utf-8", newline="\n").write(s)
    slug = f"modesty-map-train-{d}"
    meta = dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=gpu, enable_tpu=False, enable_internet=True,
                dataset_sources=["nitayke/modesty-map-inputs"], competition_sources=[], kernel_sources=[f"nitayke/modesty-map-{k}" for k in src])
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    open(f"{HERE}/{d}/kernel-metadata.json", "w", encoding="utf-8", newline="\n").write(json.dumps(meta, indent=2) + "\n")
print("wrote", list(JOBS), len(s) // 1000, "KB")
