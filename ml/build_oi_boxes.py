"""Open Images train boxes: swimwear / bra / miniskirt / shorts assigned to the Woman or Man box that
contains them. Far more swimwear than the image-level labels. Writes labels_boxes.jsonl and downloads
images (max side 512) into img_train/. Skips images with Girl/Boy/Child image-level labels.

    ml/.venv/Scripts/python -I ml/build_oi_boxes.py --woman-swim 2500 --man-swim 1200 --short 800
"""
import argparse
import csv
import io
import json
import os
import random
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

ROOT = "ml/data/openimages"
SWIM, BRA, MINI, SHORTS, WOMAN, MAN = "/m/01gkx_", "/m/01gmv2", "/m/01cmb2", "/m/01bfm9", "/m/03bt1vf", "/m/04yx4"
MINOR_MIDS = {"/m/05r655", "/m/01bl7v", "/m/0ytgt"}


def owner(box, persons):
    cx, cy = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2
    best = None
    for lab, p in persons:
        if p[0] <= cx <= p[1] and p[2] <= cy <= p[3]:
            area = (p[1] - p[0]) * (p[3] - p[2])
            if best is None or area < best[1]:
                best = (lab, area)
    return best[0] if best else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--woman-swim", type=int, default=2500)
    ap.add_argument("--man-swim", type=int, default=1200)
    ap.add_argument("--short", type=int, default=800)
    args = ap.parse_args()
    minors = set()
    for r in csv.reader(open(f"{ROOT}/meta/train-subset-imagelabels.csv", encoding="utf-8")):
        if r[2] in MINOR_MIDS:
            minors.add(r[0])
    boxes = defaultdict(list)
    for r in csv.reader(open(f"{ROOT}/meta/train-bbox-subset.csv", encoding="utf-8")):
        if r[0] in minors:
            continue
        boxes[r[0]].append((r[2], tuple(map(float, r[4:8]))))
    groups = defaultdict(list)
    labels = {}
    for i, bs in boxes.items():
        persons = [(l, b) for l, b in bs if l in (WOMAN, MAN)]
        lab = dict(swimwear_or_underwear=None, upper_thigh_skin=None, above_knee=None, man_partial=None)
        for l, b in bs:
            o = owner(b, persons)
            if l in (SWIM, BRA) and o == WOMAN:
                lab["swimwear_or_underwear"] = True
            elif l == SWIM and o == MAN:
                lab["man_partial"] = True
            elif l == MINI and o == WOMAN:
                lab["upper_thigh_skin"] = True
            elif l == SHORTS and o == WOMAN:
                lab["above_knee"] = True
        if lab["swimwear_or_underwear"]:
            groups["woman_swim"].append(i)
        elif lab["man_partial"]:
            groups["man_swim"].append(i)
        elif lab["upper_thigh_skin"] or lab["above_knee"]:
            groups["short"].append(i)
        labels[i] = lab
    rng = random.Random(0)
    chosen = {}
    for g, n in (("woman_swim", args.woman_swim), ("man_swim", args.man_swim), ("short", args.short)):
        ids = sorted(groups[g])
        rng.shuffle(ids)
        for i in ids[:n]:
            chosen[i] = g
        print(f"{g:11s} available={len(ids):6d} took={min(n, len(ids))}")
    os.makedirs(f"{ROOT}/img_train", exist_ok=True)

    def get(i):
        p = f"{ROOT}/img_train/{i}.jpg"
        if os.path.exists(p):
            return i, True
        try:
            im = Image.open(io.BytesIO(urllib.request.urlopen(
                f"https://open-images-dataset.s3.amazonaws.com/train/{i}.jpg", timeout=30).read())).convert("RGB")
            im.thumbnail((512, 512))
            im.save(p, quality=88)
            return i, True
        except Exception:  # noqa: BLE001
            return i, False

    with ThreadPoolExecutor(24) as ex:
        ok = dict(ex.map(get, chosen))
    with open(f"{ROOT}/labels_boxes.jsonl", "w") as f:
        for i, g in chosen.items():
            if ok[i]:
                f.write(json.dumps(dict(id=i, group=g, **labels[i])) + "\n")
    print("downloaded", sum(ok.values()), "of", len(chosen))


if __name__ == "__main__":
    main()
