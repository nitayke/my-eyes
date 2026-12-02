"""Extract all commercial-OK Fashionpedia train images at max side 512 with mapped labels, no gate.
The SigLIP teacher (ml/teacher.py) handles gender/age later. Afterwards the 3.3GB zip can go.

    ml/.venv/Scripts/python -I ml/extract_fashionpedia.py
"""
import io, json, os, sys, zipfile
from collections import defaultdict
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_fashionpedia import OK_LICENSES, ROOT, labels_for

meta = json.load(open(f"{ROOT}/meta/instances_attributes_train2020.json", encoding="utf-8"))
cat = {c["id"]: c["name"] for c in meta["categories"]}
att = {a["id"]: a["name"] for a in meta["attributes"]}
anns = defaultdict(list)
for a in meta["annotations"]:
    anns[a["image_id"]].append(a)
zf = zipfile.ZipFile(f"{ROOT}/train2020.zip")
names = {os.path.basename(n): n for n in zf.namelist() if n.endswith(".jpg")}
os.makedirs(f"{ROOT}/img512", exist_ok=True)
n = 0
with open(f"{ROOT}/labels_all.jsonl", "w", encoding="utf-8") as f:
    for im in meta["images"]:
        if im["license"] not in OK_LICENSES or im["file_name"] not in names:
            continue
        dst = f"{ROOT}/img512/{im['id']}.jpg"
        if not os.path.exists(dst):
            p = Image.open(io.BytesIO(zf.read(names[im["file_name"]]))).convert("RGB")
            p.thumbnail((512, 512))
            p.save(dst, quality=88)
        f.write(json.dumps(dict(id=str(im["id"]), license=im["license"], **labels_for(anns[im["id"]], cat, att))) + "\n")
        n += 1
print("extracted", n)
