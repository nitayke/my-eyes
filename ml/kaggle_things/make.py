"""Writes the free Kaggle CPU jobs of ml/kaggle_things from template.py: p0-p3 and check (600 pictures).    python ml/kaggle_things/make.py"""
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
src = open(f"{HERE}/template.py", encoding="utf-8").read().replace("__CODE__", repr(base64.b85encode(b.getvalue()).decode()))
# (group, folder, pictures or 0 for all), Kaggle collections
PARTS = [
    ([("food", "food41/", 70000), ("animals", "animals/animals/", 0), ("market", "supermarket_product_thumbnails/", 20000)],
     ["kmader/food41", "iamsouravbanerjee/animal-image-dataset-90-different-animals", "realalexanderwei/supermarket-product-images-thumbnails"]),
    ([("shop", "fashion-product-text-images-dataset/", 30000)], ["nirmalsankalana/fashion-product-text-images-dataset"]),
    ([("wikiart", "wikiart/", 40000)], ["steubk/wikiart"]),
    ([("cartoon", "cartoon_classification/", 15000), ("art", "art_dataset/", 0), ("sculpt", "sculptures6k/", 0), ("meme", "6992-labeled-meme-images-dataset/", 0)],
     ["volkandl/cartoon-classification", "moosecat/art-images-drawings-painting-sculpture-engraving", "hunter0007/6k-sculptures-dataset", "hammadjavaid/6992-labeled-meme-images-dataset"]),
]
for d, plan, sets in [(f"p{k}", (k, v, 0, 300), s) for k, (v, s) in enumerate(PARTS)] + [("check", (9, [(g, f, 80) for v, _ in PARTS for g, f, _ in v], 600, 45), [x for _, s in PARTS for x in s])]:
    s = src.replace("__PLAN__", repr(plan))
    compile(s, "run.py", "exec")
    os.makedirs(f"{HERE}/{d}", exist_ok=True)
    open(f"{HERE}/{d}/run.py", "w", encoding="utf-8", newline="\n").write(s)
    slug = f"modesty-things-{d}"
    meta = dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=["nitayke/modesty-f37-state"] + sets,
                competition_sources=[], kernel_sources=[])
    open(f"{HERE}/{d}/kernel-metadata.json", "w", encoding="utf-8", newline="\n").write(json.dumps(meta, indent=2) + "\n")
print("wrote", len(s) // 1000, "KB")
