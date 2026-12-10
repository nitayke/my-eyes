"""Kaggle CPU job (no GPU quota): a THIRD Open Images subset, ~100k photos for the "v7 recipe + more teacher-labeled
images" experiment (10 Dec 2026). Weighted to where the student is weakest: women in swimwear / summer / fitness
(skin), women in everyday clothes, plus some men and close-ups. Skips every id of fetch1 and fetch2. Same child
rule and output format as fetch2 (oi3_*.tar, oi3_meta.jsonl, images under oi/); kernel modesty-oi3-label-p*
labels them on the CPU with teacher ft7 (whole image only).

fetch2's docstring:

First fetch's docstring:

Everyday photos, not catalog: ~20k people photos with skin-related labels (beach, swimwear, fitness,
dance, shorts...), ~35k other people photos, ~10k verified no-person photos. Any image with a positive
child label is skipped (the teacher's child gate runs again later). Images are resized to max side
512 and packed into tar shards (Kaggle output has a file-count limit). Output: oi_*.tar, oi_meta.jsonl.
"""
import csv
import io
import json
import os
import random
import tarfile
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

BASE = "https://storage.googleapis.com/openimages/v7/"
URL = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
OUT = "/kaggle/working"
TMP = "/kaggle/tmp_oi"
GROUPS = {  # group -> (label names, count); skin first so the scarce swimwear/summer photos are not taken by others
    "skin3": (None, 40000),  # the SKIN set below
    "women_dressed": ({"woman", "dress", "coat", "jacket", "sweater", "blouse", "scarf", "hijab", "skirt",
                       "fashion", "street fashion", "long hair"}, 40000),
    "men": ({"man", "beard", "t-shirt", "tank top", "sleeveless shirt", "barechested", "muscle", "jeans"}, 10000),
    "closeup": ({"human face", "human hand", "human mouth", "human eye", "human nose", "lip", "eyebrow",
                 "smile", "selfie", "portrait", "cosmetics", "makeup", "nail", "eyelash", "hair"}, 10000),
}
CHILD = {"girl", "boy", "child", "baby", "toddler", "infant", "kid", "schoolchild", "teenager"}
PEOPLE = {"person", "woman", "man", "human face", "human body", "human", "human hand", "human hair",
          "human mouth", "human eye", "human nose", "human arm", "human head"}
SKIN = {"swimwear", "bikini", "brassiere", "lingerie", "undergarment", "underpants", "beach", "swimming pool",
        "swimming", "sunbathing", "shorts", "miniskirt", "physical fitness", "muscle", "bodybuilding",
        "barechested", "dance", "fashion", "model", "fashion model", "abdomen", "chest", "thigh", "leg", "navel",
        "trunk", "skin", "surfing", "volleyball", "gymnastics", "yoga", "party", "concert", "festival", "selfie",
        "dress", "fashion design", "photo shoot", "beauty", "pool", "summer", "sports", "athlete", "runway",
        "tank top", "sleeveless shirt", "crop top", "sun tanning", "water park", "beach volleyball", "cheerleading"}


def fetch(url, path):
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


def main():
    random.seed(3)
    os.makedirs(TMP, exist_ok=True)
    desc = {}
    for mid, name in csv.reader(open(fetch(BASE + "oidv7-class-descriptions.csv", f"{TMP}/desc.csv"), encoding="utf-8")):
        desc[mid] = name.lower()
    by_name = defaultdict(set)
    for mid, n in desc.items():
        by_name[n].add(mid)
    child = set().union(*(by_name[n] for n in CHILD if n in by_name))
    people = set().union(*(by_name[n] for n in PEOPLE if n in by_name))
    skin = set().union(*(by_name[n] for n in SKIN if n in by_name))
    person_mid = by_name["person"]
    group_mids = set().union(*(by_name[x] for names, _ in GROUPS.values() if names for x in names if x in by_name))
    print("mids child/people/skin", len(child), len(people), len(skin), flush=True)
    pos = defaultdict(set)
    neg_person = set()
    lab = fetch(BASE + "oidv7-train-annotations-human-imagelabels.csv", f"{TMP}/labels.csv")
    with open(lab, encoding="utf-8") as f:
        next(f)
        for line in f:
            iid, _, mid, conf = line.rstrip("\n").split(",")
            if conf == "1":
                if mid in child or mid in people or mid in skin or mid in group_mids:
                    pos[iid].add(mid)
            elif mid in person_mid:
                neg_person.add(iid)
    os.remove(lab)
    import glob
    seen = {json.loads(l)["id"] for p in glob.glob("/kaggle/input/**/oi*_meta.jsonl", recursive=True) for l in open(p)}
    print("already fetched", len(seen), flush=True)
    bad = {i for i, s in pos.items() if s & child}
    ppl = [i for i, s in pos.items() if i not in bad and i not in seen and s & people]
    pick, taken = [], set()
    for g, (names, n) in GROUPS.items():
        mids = skin if names is None else set().union(*(by_name[x] for x in names if x in by_name))
        cand = [i for i in ppl if i not in taken and pos[i] & mids]
        got = random.sample(cand, min(n, len(cand)))
        taken.update(got)
        pick += [(i, g) for i in got]
        print(f"group {g}: candidates {len(cand)}, picked {len(got)}", flush=True)
    random.shuffle(pick)

    def dl(item):
        iid, g = item
        try:
            data = urllib.request.urlopen(URL.format(iid), timeout=30).read()
            im = Image.open(io.BytesIO(data)).convert("RGB")
            im.thumbnail((512, 512))
            b = io.BytesIO()
            im.save(b, "JPEG", quality=88)
            return iid, g, b.getvalue()
        except Exception:  # noqa: BLE001
            return iid, g, None

    meta = open(f"{OUT}/oi3_meta.jsonl", "w")
    shard, tf, n = 0, None, 0
    with ThreadPoolExecutor(64) as ex:
        for iid, g, data in ex.map(dl, pick):
            if data is None:
                continue
            if tf is None or n % 5000 == 0:
                if tf:
                    tf.close()
                tf = tarfile.open(f"{OUT}/oi3_{shard:03d}.tar", "w")
                shard += 1
            ti = tarfile.TarInfo(f"oi/{iid}.jpg")  # same folder as the first fetch
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
            meta.write(json.dumps(dict(id=iid, group=g, labels=sorted(desc.get(m, m) for m in pos.get(iid, ())))) + "\n")
            n += 1
            if n % 5000 == 0:
                print("downloaded", n, flush=True)
    tf.close()
    meta.close()
    print("done", n, "images in", shard, "shards", flush=True)


main()
