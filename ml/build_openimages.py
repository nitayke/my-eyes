"""Open Images train subset with human image-level labels -> v2 labels (docs/ml-modesty-plan.md §6).

Covers what Fashionpedia lacks: swimwear / underwear (women) and shirtless / swimwear (men), plus
ordinary clothed people as negatives. No Gemini. Images labeled Girl/Boy/Child are never fetched.
Input: meta/train-subset-imagelabels.csv (filtered stream of oidv7-train-annotations-human-imagelabels.csv).

    ml/.venv/Scripts/python -I ml/build_openimages.py --per-group 3000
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
URL = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
MID = {"/m/01gkx_": "Swimwear", "/m/01g8j": "Bikini", "/m/01gmv2": "Brassiere", "/m/09hyx": "Lingerie",
       "/m/0cp1w6l": "Underpants", "/m/01cmb2": "Miniskirt", "/m/01bfm9": "Shorts", "/m/03bt1vf": "Woman",
       "/m/04yx4": "Man", "/m/05r655": "Girl", "/m/01bl7v": "Boy", "/m/0ytgt": "Child"}
FEMALE_WEAR = {"Bikini", "Brassiere", "Lingerie"}
SWIM = {"Swimwear", "Underpants"} | FEMALE_WEAR


def label(ls):
    woman, man = "Woman" in ls, "Man" in ls
    r = dict(nudity=None, swimwear_or_underwear=None, upper_thigh_skin=None, above_knee=None,
             woman_visible="yes" if woman else None, man_visible=man or None, man_partial=None)
    if woman and (ls & FEMALE_WEAR or (ls & SWIM and not man)):
        r["swimwear_or_underwear"] = True
    if woman and "Miniskirt" in ls and not man:
        r["upper_thigh_skin"] = True
    if woman and "Shorts" in ls and not man:
        r["above_knee"] = True
    if man and not woman and ls & {"Swimwear", "Underpants"}:
        r["man_partial"] = True
    if not woman and man:
        r["woman_visible"] = None  # unlabeled women may exist; leave unknown
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    pos = defaultdict(set)
    with open(f"{ROOT}/meta/train-subset-imagelabels.csv", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row[2] in MID:
                pos[row[0]].add(MID[row[2]])
    pos = {i: ls for i, ls in pos.items() if not ls & {"Girl", "Boy", "Child"}}
    groups = {
        "woman_swim": [i for i, ls in pos.items() if "Woman" in ls and ls & SWIM],
        "woman_short": [i for i, ls in pos.items() if "Woman" in ls and ls & {"Miniskirt", "Shorts"} and not ls & SWIM],
        "man_swim": [i for i, ls in pos.items() if "Man" in ls and "Woman" not in ls and ls & SWIM],
        "woman_other": [i for i, ls in pos.items() if "Woman" in ls and len(ls) == 1],
    }
    rng = random.Random(args.seed)
    chosen = {}
    for g, ids in groups.items():
        ids.sort()
        rng.shuffle(ids)
        for i in ids[:args.per_group]:
            chosen.setdefault(i, g)
        print(f"{g:12s} available={len(ids):6d} took={min(len(ids), args.per_group)}")

    os.makedirs(f"{ROOT}/img_train", exist_ok=True)

    def get(i):
        path = f"{ROOT}/img_train/{i}.jpg"
        if os.path.exists(path):
            return i, True
        try:
            im = Image.open(io.BytesIO(urllib.request.urlopen(URL.format(i), timeout=30).read())).convert("RGB")
            im.thumbnail((768, 768))
            im.save(path, quality=90)
            return i, True
        except Exception:  # noqa: BLE001
            return i, False

    with ThreadPoolExecutor(24) as ex:
        ok = dict(ex.map(get, chosen))
    with open(f"{ROOT}/labels_train.jsonl", "w", encoding="utf-8") as f:
        for i, g in chosen.items():
            if ok[i]:
                f.write(json.dumps(dict(id=i, group=g, oi=sorted(pos[i]), **label(pos[i]))) + "\n")
    print("downloaded", sum(ok.values()), "of", len(chosen))


if __name__ == "__main__":
    main()
