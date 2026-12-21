"""Embed a random sample (<= CAP per folder) of image folders under ml/data that are not in the SigLIP cache yet,
and record the full on-disk size of every folder (ml/out/group_sizes.json) so data_balance.py can reweight.
    ml/.venv/Scripts/python ml/embed_sample.py [--cap 1200]"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import teacher
import time

_replace = os.replace


def _retry_replace(a, b):  # another process (or AV) can hold the cache for a moment on Windows
    for i in range(30):
        try:
            return _replace(a, b)
        except PermissionError:
            time.sleep(2)
    return _replace(a, b)


os.replace = _retry_replace

ap = argparse.ArgumentParser(); ap.add_argument("--cap", type=int, default=1200); a = ap.parse_args()
have = set(np.load(teacher.CACHE)["paths"].tolist())
sizes, todo = {}, []
rng = random.Random(0)
for root, _, fs in os.walk("ml/data"):
    r = root.replace("\\", "/")
    imgs = sorted(f for f in fs if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    if not imgs:
        continue
    g = r.split("/")[2]
    sizes[g] = sizes.get(g, 0) + len(imgs)
    miss = [r + "/" + f for f in imgs if r + "/" + f not in have]
    if miss:
        todo.append((g, miss))
by = {}
for g, m in todo:
    by.setdefault(g, []).extend(m)
pick = []
for g, m in by.items():
    rng.shuffle(m)
    pick += m[:a.cap]
json.dump(sizes, open("ml/out/group_sizes.json", "w"))
print("groups", len(sizes), "total", sum(sizes.values()), "to embed", len(pick), flush=True)
teacher.embed(pick)
print("done", flush=True)
