"""Second Claude zone-label pool (ml/data/zones_claude2): photos cut by the region edge, the main phone L2
slice (34 of 49 phone L2 positives are cut off, ml/RESULTS.md 4 Dec), plus real phone-layout crops.

    ml/.venv/Scripts/python ml/make_cut_pool.py ml/data/zones_claude2 454

Cut crops come from zones_claude images (2 agreed votes) with a level-2 or level-3 zone: one side kept at
35-70% of its length, so zones may leave the frame; agents relabel every crop. The ext_web4 crops
(the evaluation session's public phone-layout regions, training only) are added as they are.
"""
import json
import os
import random
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import zone_votes  # noqa: E402

BATCH = 50


def main():
    out, n = sys.argv[1], int(sys.argv[2])
    os.makedirs(f"{out}/img", exist_ok=True)
    rng = random.Random(4)
    zv = zone_votes()
    src = [p for p, t in sorted(zv.items()) if t and (t.get("t_casual") == 1 or t.get("z_chest") == 1)]
    rng.shuffle(src)
    pool = []
    for k, p in enumerate(src[:n]):
        im = Image.open(p).convert("RGB")
        W, H = im.size
        side = rng.choice(["top", "bottom", "left", "right"])
        f = rng.uniform(0.35, 0.7)
        box = {"top": (0, 0, W, int(H * f)), "bottom": (0, int(H * (1 - f)), W, H),
               "left": (0, 0, int(W * f), H), "right": (int(W * (1 - f)), 0, W, H)}[side]
        q = f"{out}/img/cut_{k:04d}.jpg"
        im.crop(box).save(q, quality=90)
        pool.append(dict(id=f"c{k:05d}", path=q, why=f"cut_{side}", src=p))
    ext = sorted(os.listdir("ml/data/ext_web4/img")) if os.path.isdir("ml/data/ext_web4/img") else []
    for j, f in enumerate(ext):
        pool.append(dict(id=f"e{j:05d}", path=f"ml/data/ext_web4/img/{f}", why="ext_web4"))
    rng.shuffle(pool)
    with open(f"{out}/pool.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in pool:
            fh.write(json.dumps(r) + "\n")
    for b in range(0, len(pool), BATCH):
        with open(f"{out}/batch{b // BATCH:02d}.txt", "w", encoding="utf-8", newline="\n") as fh:
            fh.write("".join(f"{r['id']}\t{os.path.abspath(r['path'])}\n" for r in pool[b:b + BATCH]))
    print(len(pool), "rows,", (len(pool) + BATCH - 1) // BATCH, "batches")


if __name__ == "__main__":
    main()
