"""Writes the free Kaggle CPU jobs of ml/kaggle_women from template.py: p0-p4 (all pictures) and check/ (one file of every set, 1,500 pictures).

    ml/.venv/Scripts/python ml/kaggle_women/make.py && ml/.venv/Scripts/python ml/kaggle_push.py 3600 ml/kaggle_women/check
    ml/.venv/Scripts/python ml/kaggle_push.py 32400 ml/kaggle_women/p0 ml/kaggle_women/p1 ...     # five at once is all that Kaggle allows
"""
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
src = open(f"{HERE}/template.py", encoding="utf-8").read()
assert src.count("__CODE__") == 1
src = src.replace("__CODE__", repr(base64.b85encode(b.getvalue()).decode()))
# (group, dataset, column, first file (> 0: in a shuffled order), number of files or 0 for all). fashion200k's and gs-woman's files 0-2 may repeat what kaggle_social took: the trainer drops equal names only, near-copies do no harm
PARTS = [
    [("fnpa", "MnLgt/fashion_num_people", "image", 1, 60)],
    [("fnpb", "MnLgt/fashion_num_people", "image", 61, 60)],
    [("parse", "sayeed99/human_parsing_fashion_dataset", "image", 0, 0), ("atr", "mattmdjaga/human_parsing_dataset", "image", 0, 0)],
    [("df2", "SaffalPoosh/deepFashion-with-masks", "images", 0, 0), ("dfcap", "lirus18/deepfashion_with_captions", "image", 0, 0), ("dfmm", "Marqo/deepfashion-multimodal", "image", 0, 0), ("viton", "TryOnVirtual/VITON-HD-Captions", "image", 0, 0),
     ("fhc", "adhamelarabawy/fashion_human_classification", "image", 0, 0)],
    [("pexels", "yuvalkirstain/pexel_people", "image", 0, 0), ("flickr", "lmms-lab-encoder/flickr30k", "image", 0, 0), ("fpd", "MnLgt/fashion_people_detections", "image", 0, 0), ("news", "lowem1/cc_news_images", "image", 0, 0),
     ("celeb", "robot-learning-group47/celebrities_dataset", "image", 0, 0), ("wedding", "97XingChen/wedding", "image", 0, 0), ("tmdb", "ashraq/tmdb-people-image", "image", 1, 3)],
]
for d, plan in [(f"p{k}", (k, v, 0, 490)) for k, v in enumerate(PARTS)] + [("check", (9, [(g, n, c, f, 1) for v in PARTS for g, n, c, f, _ in v], 1500, 45))]:
    s = src.replace("__PLAN__", repr(plan))
    compile(s, "run.py", "exec")
    os.makedirs(f"{HERE}/{d}", exist_ok=True)
    open(f"{HERE}/{d}/run.py", "w", encoding="utf-8", newline="\n").write(s)
    slug = f"modesty-women-{d}"
    meta = dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=["nitayke/modesty-f34-state"],
                competition_sources=[], kernel_sources=[])
    open(f"{HERE}/{d}/kernel-metadata.json", "w", encoding="utf-8", newline="\n").write(json.dumps(meta, indent=2) + "\n")
print("wrote", len(s) // 1000, "KB")
