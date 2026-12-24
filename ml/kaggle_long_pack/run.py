"""Kaggle CPU job (free): the rows of the long training with the bytes of their images in a few big files, as ml/modal_long.py::pack makes them on Modal.
PACK = "base": the rows of f29; "oi6": the photos of ml/kaggle_oi_fetch6; "oi7": those of ml/kaggle_commons3 (their near-copies of test pictures go on the trainer's --drop list,
made on the PC); "oi8": those of ml/kaggle_oi_fetch7. The GPU job (ml/kaggle_long) reads this kernel's output.
"""
import glob
import json
import os
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

PACK = "base"
OUT, T0 = "/kaggle/working", time.time()
SHARDS = ["train-bin", "phone-synth", "zone-labels", "ft8-packs", "f16-inputs", "f19-inputs", "f21-inputs"]
TARS = ["oi-fetch", "oi-fetch2", "oi-fetch3", "oi-fetch4", "oi-fetch5-p0", "oi-fetch5-p1", "oi-fetch5-p2", "oi-fetch5-p3"]


def say(*a):
    print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)


where = {}
for d, _, fs in os.walk("/kaggle/input"):
    for f in fs:
        where.setdefault(f, []).append(os.path.join(d, f))


def one(name, folder=""):
    hits = [p for p in where.get(name, []) if folder in p]
    if not hits:
        raise SystemExit(f"missing {folder} {name}")
    return hits[0]


def load(f):
    return json.load(open(f, encoding="utf-8"))


def archives(slug, end):
    return sorted(p for f, ps in where.items() if f.endswith(end) for p in ps if f"/modesty-{slug}/" in p)


if PACK == "base":
    rows = load(one("soft_labels_ft10.json"))
    f16 = {r["path"] for r in load(one("pack.json", "/modesty-f16-inputs/"))}
    for r in rows:
        if r["path"] in f16:
            r["sample_w"] = 1.0
    extra = sorted(p for f, ps in where.items() if f.startswith("soft_labels_oi3_p") or f.startswith("soft_labels_oi4_p") for p in ps) + [one("soft_labels_oi5.json")]
    jobs = [(a, "") for s in SHARDS for a in archives(s, ".shard")] + [(a, "/kaggle/tmp/") for s in TARS for a in archives(s, ".tar")]
else:
    rows = []
    first, slugs = {"oi6": ("soft_labels_oi6", [f"oi-fetch6-p{k}" for k in range(4)]), "oi7": ("soft_labels_oi7", ["commons3", "commons3b-out"]),
                    "oi8": ("soft_labels_oi7_p", [f"oi-fetch7-p{k}" for k in range(4)])}[PACK]
    extra = sorted(p for f, ps in where.items() if f.startswith(first) and f.endswith(".json") for p in ps)
    jobs = [(a, "/kaggle/tmp/") for s in slugs for a in archives(s, ".tar") + archives(s, ".shard")]  # commons3b ran out of its time, so its photos came back as a dataset of .shard files
gone = set(load(one("zone_labels.json"))["drop"]) | set(load(one("ft10_extra.json"))["drop"])  # the second list: may show a minor
have, n0 = {r["path"] for r in rows}, len(rows)
for f in extra:
    for r in load(f):
        if r["path"] not in have:
            have.add(r["path"])
            rows.append(r)
n = len(rows)
rows = [r for r in rows if r["path"] not in gone]
say(f"{n0} rows + {n - n0} from {[os.path.basename(f) for f in extra]}; {n - len(rows)} out; {len(jobs)} archives; free {shutil.disk_usage(OUT).free / 1e9:.0f} GB")
if PACK == "base" and n - len(rows) < 200:
    raise SystemExit("the drop lists did not match the paths")
need = {r["path"] for r in rows}


def pack(job):
    src, pre = job
    out = f"{PACK}_{os.path.basename(os.path.dirname(src)).replace('modesty-', '').replace('-', '_')}_{os.path.basename(src).split('.')[0]}.bin"
    at, off = {}, 0
    with tarfile.open(src) as tf, open(f"{OUT}/{out}", "wb") as f:
        for m in tf:
            key = pre + m.name.lstrip("./")
            if m.isfile() and key in need and key not in at:
                b = tf.extractfile(m).read()
                f.write(b)
                at[key] = [out, off, len(b)]
                off += len(b)
    if not off:
        os.remove(f"{OUT}/{out}")
    return at


img = {}
with ThreadPoolExecutor(6) as ex:
    for k, (job, w) in enumerate(zip(jobs, ex.map(pack, jobs))):
        for key, v in w.items():
            img.setdefault(key, v)
        if k % 10 == 0 or not w:
            say(os.path.basename(job[0]), len(w), "images")
done = [dict(r, img=img[r["path"]]) for r in rows if r["path"] in img]
miss = [r["path"] for r in rows if r["path"] not in img]
json.dump(done, open(f"{OUT}/rows_{PACK}.json", "w"))
size = sum(os.path.getsize(f) for f in glob.glob(f"{OUT}/{PACK}_*.bin"))
say(f"{len(done)} rows with an image, {len(miss)} without {miss[:4]}; {size / 1e9:.1f} GB; {sum('/phone_train/' in r['path'] for r in done)} real phone regions")
if PACK == "base":
    json.dump([os.path.basename(p) for p in load(one("ft8_extra.json")).get("boost", {})], open(f"{OUT}/boost_ids.json", "w"))
