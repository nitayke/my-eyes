"""Writes the free Kaggle CPU jobs of ml/kaggle_mistakes from template.py: p0-p6 and check (600 pictures).    python ml/kaggle_mistakes/make.py"""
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
# (group, folder, first picture, pictures or 0 for all), Kaggle collections; no anime: its figures look like children
PARTS = [
    ([("food", "food41/", 70000, 0), ("fruit", "fruit-and-vegetable-image-recognition/", 0, 0), ("memotion", "memotion-dataset-7k/", 0, 0), ("sop", "stanford-online-products/", 0, 0)],
     ["kmader/food41", "kritikseth/fruit-and-vegetable-image-recognition", "williamscott701/memotion-dataset-7k", "ryanholbrook/stanford-online-products"]),
    ([("places", "places2-mit-dataset/", 0, 600000)], ["nickj26/places2-mit-dataset"]),
    ([("coco", "coco-2017-dataset/", 0, 0), ("product", "visual-product-recognition/", 0, 0)], ["awsaf49/coco-2017-dataset", "warcoder/visual-product-recognition"]),
    ([("wikiart", "wikiart/", 40000, 0)], ["steubk/wikiart"]),
    ([("film", "letterboxd/", 0, 300000)], ["gsimonx37/letterboxd"]),
    ([("women", f"rows:women{k}", 0, 0) for k in range(5)] + [("social", "rows:soc0", 0, 0)], [f"kernel:modesty-women-p{k}" for k in range(5)] + ["kernel:modesty-social"]),
    ([("oi8", "rows:oi8", 0, 0), ("base", "rows:base", 0, 200000)], ["kernel:modesty-clean-oi", "kernel:modesty-clean-base"]),
]
APP = {"f37n.pt": .43}
# The same pictures for the app's model and a candidate (1 Jan 2027): pictures that nobody was trained on and that were not chosen by either model, so the numbers of mistakes can be compared. NEW: file and bar, in the dataset modesty-f39-try
NEW = json.load(open(f"{HERE}/candidates.json"))
FRESH = [
    ([("film", "letterboxd/", 350000, 0)], ["gsimonx37/letterboxd"]),
    ([("places", "places2-mit-dataset/", 200000, 0)], ["nickj26/places2-mit-dataset"]),
    ([("fashion", "fashion-product-images-dataset/", 0, 0)], ["paramaggarwal/fashion-product-images-dataset"]),
]
for d, plan, sets in [(f"new{k}", (7 + k, v, 0, 170, {**APP, **NEW}), s + ["nitayke/modesty-f39-try"]) for k, (v, s) in enumerate(FRESH)] + [(f"p{k}", (k, v, 0, 480, APP), s) for k, (v, s) in enumerate(PARTS)] + [("check", (9, [(g, f, a, 300) for v, _ in PARTS[:1] + PARTS[2:3] for g, f, a, _ in v], 0, 60, APP), [x for _, s in PARTS[:1] + PARTS[2:3] for x in s])]:
    s = src.replace("__PLAN__", repr(plan))
    compile(s, "run.py", "exec")
    os.makedirs(f"{HERE}/{d}", exist_ok=True)
    open(f"{HERE}/{d}/run.py", "w", encoding="utf-8", newline="\n").write(s)
    slug = f"modesty-mistakes-{d}"
    meta = dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=["nitayke/modesty-f37-state", "nitayke/modesty-teachers-v9"] + [v for v in sets if ":" not in v],
                competition_sources=[], kernel_sources=["nitayke/" + v[7:] for v in sets if v.startswith("kernel:")])
    open(f"{HERE}/{d}/kernel-metadata.json", "w", encoding="utf-8", newline="\n").write(json.dumps(meta, indent=2) + "\n")
print("wrote", len(s) // 1000, "KB")
