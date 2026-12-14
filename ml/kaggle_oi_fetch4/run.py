"""Kaggle CPU job (no GPU quota): Open Images swimwear / summer / fitness photos picked by MACHINE-generated labels.

Why: fetch1 + fetch2 used up the human-verified skin photos (fetch3 found 0 left, 10 Dec 2026). The machine labels
(oidv7-train-annotations-machine-imagelabels.csv, 7.3 GB, streamed, never stored) cover far more images; they are
noisier, but the teacher (ft7) relabels every image anyway, so a wrong tag only costs a download.
Pick: an image needs a person-like label (conf >= 0.7) and a SKIN label (conf >= MIN_CONF); core swimwear labels
first, then the wider summer / fitness set. Child rule, stricter than fetch2: dropped on any child label, human-verified
positive OR machine conf >= 0.3. Skips every id of fetch1-3. Output like fetch3: oi4_*.tar (images under oi/, max side
512), oi4_meta.jsonl; kernels modesty-oi4-label-p* label them on the CPU (ml/kaggle_oi3_label, IN_PREFIX=oi4).
"""
import csv
import glob
import io
import json
import os
import random
import tarfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

BASE = "https://storage.googleapis.com/openimages/v7/"
URL = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
OUT = "/kaggle/working"
TMP = "/kaggle/tmp_oi"
MIN_CONF = 0.7
CHILD_CONF = 0.3
GROUPS = [  # (group, label names, count), filled in order
    ("swim", {"swimwear", "bikini", "brassiere", "lingerie", "undergarment", "underpants", "one-piece swimsuit",
              "swimsuit bottom", "swimsuit top", "sunbathing", "sun tanning", "beach", "swimming pool", "swimming",
              "water park", "pool"}, 30000),
    ("summer_fit", {"shorts", "miniskirt", "physical fitness", "bodybuilding", "barechested", "abdomen", "navel",
                    "thigh", "trunk", "crop top", "tank top", "sleeveless shirt", "yoga", "gymnastics", "dance",
                    "beach volleyball", "cheerleading", "surfing", "summer", "fashion model", "photo shoot", "runway",
                    "model", "leg", "chest", "skin"}, 20000),
]
CHILD = {"girl", "boy", "child", "baby", "toddler", "infant", "kid", "schoolchild", "teenager"}
PEOPLE = {"person", "woman", "man", "human body", "human", "human leg", "human arm", "human head", "human face",
          "lady", "model", "fashion model"}


def lines(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        f = io.TextIOWrapper(r, encoding="utf-8")
        next(f)
        yield from f


def main():
    random.seed(4)
    os.makedirs(TMP, exist_ok=True)
    urllib.request.urlretrieve(BASE + "oidv7-class-descriptions.csv", f"{TMP}/desc.csv")
    desc = {mid: name.lower() for mid, name in csv.reader(open(f"{TMP}/desc.csv", encoding="utf-8"))}
    by_name = defaultdict(set)
    for mid, n in desc.items():
        by_name[n].add(mid)
    mids = lambda names: set().union(*(by_name[n] for n in names if n in by_name))  # noqa: E731
    child, people = mids(CHILD), mids(PEOPLE)
    gmids = [(g, mids(names), n) for g, names, n in GROUPS]
    for g, m, n in gmids:
        print("group", g, "mids", len(m), flush=True)
    want = people | set().union(*(m for _, m, _ in gmids))
    bad = set()
    for line in lines(BASE + "oidv7-train-annotations-human-imagelabels.csv"):  # human-verified child -> out
        iid, _, mid, conf = line.rstrip("\n").split(",")
        if conf == "1" and mid in child:
            bad.add(iid)
    print("human child images", len(bad), flush=True)
    has_person, tags = set(), defaultdict(set)
    for k, line in enumerate(lines(BASE + "oidv7-train-annotations-machine-imagelabels.csv")):
        iid, _, mid, conf = line.rstrip("\n").split(",")
        c = float(conf)
        if mid in child and c >= CHILD_CONF:
            bad.add(iid)
        elif c >= MIN_CONF and mid in want:
            if mid in people:
                has_person.add(iid)
            else:
                tags[iid].add(mid)
        if k % 20_000_000 == 0:
            print("machine rows", k, "tagged", len(tags), flush=True)
    seen = {json.loads(l)["id"] for p in glob.glob("/kaggle/input/**/oi*_meta.jsonl", recursive=True) for l in open(p)}
    print("already fetched", len(seen), "child-dropped", len(bad), flush=True)
    ok = [i for i in has_person if i not in bad and i not in seen]
    pick, taken = [], set()
    for g, m, n in gmids:
        cand = [i for i in ok if i not in taken and tags[i] & m]
        got = random.sample(cand, min(n, len(cand)))
        taken.update(got)
        pick += [(i, g) for i in got]
        print(f"group {g}: candidates {len(cand)}, picked {len(got)}", flush=True)
    random.shuffle(pick)

    errors = Counter()

    def dl(item):
        """Download with retries: v1 lost 75% of 38k picks (errors not logged); 404s are final, the rest back off."""
        iid, g = item
        for attempt in range(4):
            try:
                data = urllib.request.urlopen(URL.format(iid), timeout=30).read()
                im = Image.open(io.BytesIO(data)).convert("RGB")
                im.thumbnail((512, 512))
                b = io.BytesIO()
                im.save(b, "JPEG", quality=88)
                return iid, g, b.getvalue()
            except urllib.error.HTTPError as e:
                err = f"http{e.code}"
                if e.code == 404:
                    break
            except Exception as e:  # noqa: BLE001
                err = type(e).__name__
            time.sleep(2 ** attempt + random.random())
        errors[err] += 1
        return iid, g, None

    meta = open(f"{OUT}/oi4_meta.jsonl", "w")
    shard, tf, n = 0, None, 0
    with ThreadPoolExecutor(24) as ex:
        for iid, g, data in ex.map(dl, pick):
            if data is None:
                continue
            if tf is None or n % 5000 == 0:
                if tf:
                    tf.close()
                tf = tarfile.open(f"{OUT}/oi4_{shard:03d}.tar", "w")
                shard += 1
            ti = tarfile.TarInfo(f"oi/{iid}.jpg")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
            meta.write(json.dumps(dict(id=iid, group=g, labels=sorted(desc.get(m, m) for m in tags[iid]))) + "\n")
            n += 1
            if n % 5000 == 0:
                print("downloaded", n, "errors", dict(errors), flush=True)
    tf.close()
    meta.close()
    print("errors", dict(errors), flush=True)
    print("done", n, "images in", shard, "shards", flush=True)


main()
