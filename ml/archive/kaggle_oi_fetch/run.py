"""Kaggle CPU job (no GPU quota): pick and download a diverse Open Images train subset.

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
N_SKIN, N_PEOPLE, N_NEG = 20000, 35000, 10000
CHILD = {"girl", "boy", "child", "baby", "toddler", "infant", "kid", "schoolchild", "teenager"}
PEOPLE = {"person", "woman", "man", "human face", "human body", "human"}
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
    random.seed(0)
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
    print("mids child/people/skin", len(child), len(people), len(skin), flush=True)
    pos = defaultdict(set)
    neg_person = set()
    lab = fetch(BASE + "oidv7-train-annotations-human-imagelabels.csv", f"{TMP}/labels.csv")
    with open(lab, encoding="utf-8") as f:
        next(f)
        for line in f:
            iid, _, mid, conf = line.rstrip("\n").split(",")
            if conf == "1":
                if mid in child or mid in people or mid in skin:
                    pos[iid].add(mid)
            elif mid in person_mid:
                neg_person.add(iid)
    os.remove(lab)
    bad = {i for i, s in pos.items() if s & child}
    ppl = [i for i, s in pos.items() if i not in bad and s & people]
    sk = [i for i in ppl if pos[i] & skin]
    other = [i for i in ppl if not pos[i] & skin]
    neg = [i for i in neg_person if i not in pos]
    print(f"people {len(ppl)} skin {len(sk)} other {len(other)} neg {len(neg)} child-dropped {len(bad)}", flush=True)
    pick = ([(i, "skin") for i in random.sample(sk, min(N_SKIN, len(sk)))] +
            [(i, "people") for i in random.sample(other, min(N_PEOPLE, len(other)))] +
            [(i, "neg") for i in random.sample(neg, min(N_NEG, len(neg)))])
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

    meta = open(f"{OUT}/oi_meta.jsonl", "w")
    shard, tf, n = 0, None, 0
    with ThreadPoolExecutor(64) as ex:
        for iid, g, data in ex.map(dl, pick):
            if data is None:
                continue
            if tf is None or n % 5000 == 0:
                if tf:
                    tf.close()
                tf = tarfile.open(f"{OUT}/oi_{shard:03d}.tar", "w")
                shard += 1
            ti = tarfile.TarInfo(f"oi/{iid}.jpg")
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
