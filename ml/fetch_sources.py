"""Fetch a small, balanced sample of public Open Images (validation split) for the exposure classes.

Images: CC BY 2.0 (per Open Images); labels: CC BY 4.0. Only human-verified positive image-level
labels are used for sampling. Images labeled Girl/Boy/Child are skipped up front (minors never
enter the data; Gemini's apparent_age filter is a second gate).

    ml/.venv/Scripts/python -I ml/fetch_sources.py --per-bucket 80

Writes ml/data/openimages/img/<id>.jpg (max side 768) and ml/data/openimages/sample.csv.
"""
import argparse
import csv
import io
import os
import random
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

ROOT = "ml/data/openimages"
URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"

# Buckets only steer sampling toward every class; the class itself comes from Gemini.
BUCKETS = {
    "swim_underwear": ["Bikini", "Swimwear", "Brassiere", "Lingerie", "Underpants"],
    "short": ["Miniskirt", "Shorts", "Abdomen"],
    "casual": ["T-shirt", "Skirt", "Dress"],
    "woman": ["Woman"],
    "man": ["Man"],
    "fashion": ["Fashion", "Jeans", "Suit", "Sports uniform", "Human body"],
}
MINORS = ["Girl", "Boy", "Child"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-bucket", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    names = {}
    with open(f"{ROOT}/meta/oidv7-class-descriptions.csv", encoding="utf-8") as f:
        for row in csv.reader(f):
            names[row[0]] = row[1]
    wanted = {n for ns in BUCKETS.values() for n in ns} | set(MINORS)
    pos = defaultdict(set)
    with open(f"{ROOT}/meta/oidv7-val-annotations-human-imagelabels.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n = names.get(row["LabelName"])
            if n in wanted and row["Confidence"] == "1":
                pos[row["ImageID"]].add(n)
    rng = random.Random(args.seed)
    chosen = {}
    for bucket, labels in BUCKETS.items():
        cands = sorted(i for i, ls in pos.items()
                       if ls & set(labels) and not ls & set(MINORS) and i not in chosen)
        rng.shuffle(cands)
        for i in cands[:args.per_bucket]:
            chosen[i] = bucket
        print(f"{bucket:15s} candidates={len(cands):5d} took={min(len(cands), args.per_bucket)}")

    os.makedirs(f"{ROOT}/img", exist_ok=True)

    def get(i):
        path = f"{ROOT}/img/{i}.jpg"
        if os.path.exists(path):
            return i, True
        try:
            data = urllib.request.urlopen(URL.format(i), timeout=30).read()
            im = Image.open(io.BytesIO(data)).convert("RGB")
            im.thumbnail((768, 768))
            im.save(path, quality=90)
            return i, True
        except Exception as e:  # noqa: BLE001 - a missing image is just skipped
            print("skip", i, e)
            return i, False

    with ThreadPoolExecutor(16) as ex:
        ok = dict(ex.map(get, chosen))
    with open(f"{ROOT}/sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "bucket", "oi_labels"])
        for i, b in chosen.items():
            if ok.get(i):
                w.writerow([i, b, "|".join(sorted(pos[i]))])
    print("downloaded", sum(ok.values()), "of", len(chosen))


if __name__ == "__main__":
    main()
