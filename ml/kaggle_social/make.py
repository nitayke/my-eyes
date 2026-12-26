"""Writes the jobs of ml/kaggle_social from template.py: run/ (two T4s, all pictures) and check/ (the same on a free CPU with 300 pictures, to see that it runs to the end).

    ml/.venv/Scripts/python ml/kaggle_social/make.py && ml/.venv/Scripts/python ml/kaggle_push.py 3000 ml/kaggle_social/check
"""
import base64
import io
import json
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
b = io.BytesIO()
with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("merge_teachers.py", "train_long.py", "train_tpu.py", "train_student.py", "phone_look.py", "dataset.py", "levels.py", "exp0_eval.py"):
        z.write(os.path.join(HERE, "..", f), f)
src = open(f"{HERE}/template.py", encoding="utf-8").read()
assert src.count("__CODE__") == 1
src = src.replace("__CODE__", repr(base64.b85encode(b.getvalue()).decode()))
# not taken: Dhruv-goyal/memes_with_captions (one template again and again), scene-genie/instagram-dataset-big (3% women, the child gate drops 60%)
SETS = [("yt", "l3afai/youtube-thumbnails", 0), ("shop", "Marqo/marqo-gs-woman-fashion", 3), ("ig", "kkcosmos/instagram-images-with-captions", 0), ("model", "Marqo/fashion200k", 2), ("posters", "skvarre/movie_posters-100k", 6)]
for d, gpu, plan in (("run", True, (SETS, 0, 62)), ("check", False, ([(g, n, 1) for g, n, _ in SETS], 300, 40))):
    s = src.replace("__PLAN__", repr(plan))
    compile(s, "run.py", "exec")
    os.makedirs(f"{HERE}/{d}", exist_ok=True)
    open(f"{HERE}/{d}/run.py", "w", encoding="utf-8", newline="\n").write(s)
    slug = "modesty-social" + ("" if gpu else "-check")
    meta = dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=gpu, enable_tpu=False, enable_internet=True, dataset_sources=["nitayke/modesty-f31-inputs"],
                competition_sources=[], kernel_sources=[f"nitayke/modesty-teacher-{n}" for n in ("ft8", "ft10", "ft12", "ft14")] + ["nitayke/modesty-long-f31end"])
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    open(f"{HERE}/{d}/kernel-metadata.json", "w", encoding="utf-8", newline="\n").write(json.dumps(meta, indent=2) + "\n")
print("wrote", len(s) // 1000, "KB")
