"""Open Images validation images with no people (food, objects, text, scenes) as negatives.
An image qualifies when it has >=4 human-verified positive labels and no person-related label at all.

    ml/.venv/Scripts/python -I ml/fetch_negatives.py 1500
"""
import csv, io, json, os, random, sys, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

ROOT = "ml/data/openimages"
PERSONISH = {"Person", "Man", "Woman", "Boy", "Girl", "Child", "Human face", "Human body", "Human head",
             "Human hand", "Human arm", "Human leg", "Human hair", "Human eye", "Human mouth", "Human nose",
             "Clothing", "Fashion", "Dress", "Swimwear", "Selfie", "Smile", "People", "Crowd", "Team",
             "Fun", "Event", "Model", "Beauty", "Lady", "Gentleman", "Skin", "Joint", "Shoulder", "Muscle"}
names = {r[0]: r[1] for r in csv.reader(open(f"{ROOT}/meta/oidv7-class-descriptions.csv", encoding="utf-8"))}
pos, bad = defaultdict(int), set()
for r in csv.DictReader(open(f"{ROOT}/meta/oidv7-val-annotations-human-imagelabels.csv", encoding="utf-8")):
    if r["Confidence"] != "1":
        continue
    if names.get(r["LabelName"]) in PERSONISH:
        bad.add(r["ImageID"])
    pos[r["ImageID"]] += 1
ids = sorted(i for i, n in pos.items() if n >= 4 and i not in bad)
random.Random(0).shuffle(ids)
ids = ids[:int(sys.argv[1])]
os.makedirs(f"{ROOT}/img_neg", exist_ok=True)

def get(i):
    p = f"{ROOT}/img_neg/{i}.jpg"
    if os.path.exists(p):
        return i, True
    try:
        im = Image.open(io.BytesIO(urllib.request.urlopen(
            f"https://open-images-dataset.s3.amazonaws.com/validation/{i}.jpg", timeout=30).read())).convert("RGB")
        im.thumbnail((512, 512)); im.save(p, quality=88); return i, True
    except Exception:
        return i, False

with ThreadPoolExecutor(16) as ex:
    ok = dict(ex.map(get, ids))
with open(f"{ROOT}/labels_nopeople.jsonl", "w") as f:
    for i in ids:
        if ok[i]:
            f.write(json.dumps({"id": i}) + "\n")
print("candidates", len(pos), "no-people", len(ids), "downloaded", sum(ok.values()))
