"""Kaggle CPU job (no GPU quota): a fifth Open Images subset for the long distillation (f27), picked by MACHINE-generated labels.

Why: a long training shows every image hundreds of times, so it needs many different ones, and no human labels: the teachers score every view online.
The student covers three times as much as its teachers on ordinary dressed women (30% against 11% at the same recall) and on pictures without a person
(5.6% against 2.1%; drawings, crowds), so that is what is picked. The human-verified women of Open Images are used up (fetch3).
Child rule as in fetch4: out on any child label, human-verified or machine conf >= 0.3; ml/kaggle_oi5_gate drops whatever still may show a minor.
Only the 1.74M photos of the "boxable" list are hosted (version 1, 24 Dec 2026: 81% of the picks were 404), so the picks come from that list.
Every part (PART of NPARTS) reads all the labels, makes the same list and downloads its share. Skips the ids of fetch1-4.
Output: oi5p<part>_*.tar (images under oi/, max side 448), oi5p<part>_meta.jsonl.
Written per part by ml/kaggle_oi_fetch5/make_parts.py.
"""
import csv
import glob
import io
import json
import random
import os
import tarfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

PART, NPARTS = 0, 4
BASE = "https://storage.googleapis.com/openimages/v7/"
HOSTED = "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
URL = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
OUT, TMP = "/kaggle/working", "/kaggle/tmp_oi"
MIN_CONF, ANY_CONF = 0.7, 0.3
CHILD = {"girl", "boy", "child", "baby", "toddler", "infant", "kid", "schoolchild", "teenager", "child model", "play", "playground", "school", "kindergarten",
         "birth", "childbirth", "pregnancy", "family", "son", "daughter", "sibling"}
PEOPLE = {"person", "woman", "man", "human body", "human", "human leg", "human arm", "human head", "human face", "lady", "model", "fashion model", "gentleman",
          "bride", "groom", "people", "crowd", "human hair", "human hand", "human mouth", "human eye", "human nose", "human ear", "human foot", "selfie",
          "portrait", "face", "facial expression", "hairstyle", "long hair", "skin", "clothing", "dress", "beard", "smile", "chest", "abdomen", "thigh", "leg",
          "muscle", "arm", "hand", "finger", "neck", "shoulder", "swimwear", "bikini", "lingerie", "undergarment", "sports", "dance", "performance", "team", "event"}
GROUPS = [  # (group, needs a person label, label names, count), filled in order
    ("dressed", True, {"dress", "gown", "wedding dress", "bridal clothing", "bride", "formal wear", "cocktail dress", "day dress", "evening gown", "skirt", "blouse",
                       "hijab", "abaya", "sari", "kimono", "hanbok", "lady", "woman", "long hair", "beauty", "fashion", "street fashion", "fashion design",
                       "photo shoot", "haute couture", "bridal party dress", "outerwear", "sweater", "cardigan", "coat", "scarf", "jeans", "denim", "tights",
                       "leggings", "costume", "folk costume", "tradition", "blond", "brown hair", "black hair", "red hair", "eyewear"}, 100000),
    ("people", True, {"crowd", "party", "concert", "festival", "ceremony", "wedding reception", "wedding", "event", "audience", "tourism", "market", "street",
                      "marathon", "running", "jogging", "exercise", "team", "dance", "performance", "selfie", "gentleman", "suit", "beard", "man", "facial hair",
                      "singer", "musician", "public event", "social group", "vacation", "recreation", "leisure", "sitting", "conversation", "nail", "hand", "leg",
                      "chest", "neck", "shoulder", "lip", "eyebrow", "cosmetics", "makeover"}, 45000),
    ("art", False, {"cartoon", "animated cartoon", "animation", "anime", "manga", "comics", "comic book", "illustration", "drawing", "sketch", "painting", "sculpture",
                    "statue", "classical sculpture", "bronze sculpture", "figurine", "doll", "toy", "action figure", "mannequin", "mural", "graffiti", "poster",
                    "album cover", "art", "fictional character", "video game software", "pc game", "games", "clip art", "graphics", "graphic design", "map",
                    "diagram", "screenshot", "advertising", "magazine", "flyer", "brochure", "banner", "logo", "web page", "display advertising", "visual arts"}, 35000),
    ("nobody", None, None, 45000),  # no label of a person, a body part or clothes at all
]


def lines(url):
    for attempt in range(4):  # the big file is read once from start to end; a broken connection starts it again
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                f = io.TextIOWrapper(r, encoding="utf-8")
                next(f)
                yield from f
            return
        except (OSError, urllib.error.URLError) as e:
            print("reading again:", type(e).__name__, flush=True)
            time.sleep(10)


def main():
    t0 = time.time()
    os.makedirs(TMP, exist_ok=True)
    urllib.request.urlretrieve(BASE + "oidv7-class-descriptions.csv", f"{TMP}/desc.csv")
    desc = {mid: name.lower() for mid, name in csv.reader(open(f"{TMP}/desc.csv", encoding="utf-8"))}
    by_name = defaultdict(set)
    for mid, n in desc.items():
        by_name[n].add(mid)
    mids = lambda names: set().union(*(by_name[n] for n in names if n in by_name))  # noqa: E731
    child, people = mids(CHILD), mids(PEOPLE)
    gmids = [(g, need, mids(names or ()), n) for g, need, names, n in GROUPS]
    for (g, _, m, _), (_, _, names, _) in zip(gmids, GROUPS):
        print("group", g, "labels", len(m), "| not in Open Images:", sorted(x for x in names or () if x not in by_name), flush=True)
    print("child labels", len(child), "| not in Open Images:", sorted(x for x in CHILD if x not in by_name), "| people labels", len(people), flush=True)
    bad, somebody = set(), set()
    for line in lines(BASE + "oidv7-train-annotations-human-imagelabels.csv"):
        iid, _, mid, conf = line.rstrip("\n").split(",")
        if conf == "1":
            if mid in child:
                bad.add(iid)
            elif mid in people:
                somebody.add(iid)
    print("human child images", len(bad), "human people images", len(somebody), flush=True)
    hosted = {line.split(",", 1)[0] for line in lines(HOSTED)}
    print("hosted photos", len(hosted), f"{time.time() - t0:.0f} s", flush=True)
    core = mids({"person", "woman", "man", "human body", "human", "human face", "human head", "lady", "model", "fashion model", "gentleman", "bride", "people"})
    want = set().union(*(m for _, _, m, _ in gmids))
    has_person, tags, sample = set(), defaultdict(set), set()
    few = {f"{k:02x}" for k in range(16)}  # ids are random hex numbers: 16 of 256 endings = 6% of the hosted photos, enough for the group without labels
    for k, line in enumerate(lines(BASE + "oidv7-train-annotations-machine-imagelabels.csv")):
        iid, _, mid, conf = line.rstrip("\n").split(",")
        c = float(conf)
        if c < ANY_CONF or iid not in hosted:
            continue
        if iid[-2:] in few:
            sample.add(iid)
        if mid in child:
            bad.add(iid)
        elif mid in people:
            somebody.add(iid)
        if c >= MIN_CONF:
            if mid in core:
                has_person.add(iid)
            if mid in want:
                tags[iid].add(mid)
        if k % 20_000_000 == 0:
            print("machine rows", k, "tagged", len(tags), f"{time.time() - t0:.0f} s", flush=True)
    seen = {json.loads(l)["id"] for p in glob.glob("/kaggle/input/**/oi*_meta.jsonl", recursive=True) for l in open(p)}
    print("already fetched", len(seen), "child-dropped", len(bad), "with people", len(somebody), "sample for nobody", len(sample), flush=True)
    if len(seen) < 150000:
        raise SystemExit("the lists of the earlier fetches are missing")
    rng, pick, taken = random.Random(5), [], set()
    for g, need, m, n in gmids:
        if g == "nobody":
            cand = [i for i in sample if i not in somebody]
        elif need:
            cand = [i for i, t in tags.items() if t & m and i in has_person]
        else:
            cand = [i for i, t in tags.items() if t & m]
        cand = sorted(i for i in cand if i not in bad and i not in seen and i not in taken)  # sorted: every part must draw the same list
        got = rng.sample(cand, min(n, len(cand)))
        taken.update(got)
        pick += [(i, g) for i in got]
        print(f"group {g}: candidates {len(cand)}, picked {len(got)}", flush=True)
    rng.shuffle(pick)
    pick = pick[PART::NPARTS]
    print(f"part {PART} of {NPARTS}: {len(pick)} images, {time.time() - t0:.0f} s, first {pick[0]}", flush=True)
    errors, kept = Counter(), Counter()

    def dl(item):
        iid, g = item
        for attempt in range(4):
            try:
                data = urllib.request.urlopen(URL.format(iid), timeout=30).read()
                im = Image.open(io.BytesIO(data))
                im.draft("RGB", (896, 896))
                im = im.convert("RGB")
                im.thumbnail((448, 448))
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

    name = f"oi5p{PART}"
    shard, tf, n = 0, None, 0
    with open(f"{OUT}/{name}_meta.jsonl", "w") as meta, ThreadPoolExecutor(48) as ex:
        for k in range(0, len(pick), 5000):  # in pieces: ex.map would keep every finished image in memory
            tf = tarfile.open(f"{OUT}/{name}_{shard:03d}.tar", "w")
            shard += 1
            for iid, g, data in ex.map(dl, pick[k:k + 5000]):
                if data is None:
                    continue
                ti = tarfile.TarInfo(f"oi/{iid}.jpg")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
                meta.write(json.dumps(dict(id=iid, group=g, labels=sorted(desc.get(m, m) for m in tags.get(iid, ())))) + "\n")
                kept[g] += 1
                n += 1
            tf.close()
            print("asked", min(k + 5000, len(pick)), "downloaded", n, "errors", dict(errors), f"{time.time() - t0:.0f} s", flush=True)
    print("done", n, "images in", shard, "shards", dict(kept), "errors", dict(errors), flush=True)


main()
