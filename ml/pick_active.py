"""Pick untrusted training images for Gemini labeling and stage them for label-in-place.

    ml/.venv/Scripts/python ml/pick_active.py nude_neg ml/data/active5 1500
    ml/.venv/Scripts/python ml/pick_active.py hard ml/data/active6 1500

Modes:
  nude_neg : swimwear / lingerie / shirtless-men images (Open Images groups, Commons bikini and
             topless men) whose t_nude is unknown, ranked by the base teacher's t_nude score (most
             nude-looking first, the hardest negatives), plus 20% random from the same pool.
             Fixes "nude fires on bikinis": the training set had almost no trusted t_nude = 0 there.
  hard     : untrusted images the teacher is unsure about on t_reveal / t_casual / t_manpart,
             or scores high on t_reveal while a man-only / no-woman image is likely.
Copies go to <out>/img/<id>.jpg with <out>/map.json {id: source path}; dataset.build() applies the
Gemini labels (<out>/labels_gemini_v2.jsonl) to the SOURCE path, so nothing is duplicated.
Then: ml/.venv/Scripts/python -I ml/label_gemini.py <out>/img --out <out>/labels_gemini_v2.jsonl
      --model gemini-3.5-flash-lite --prompt-version 2
"""
import json
import os
import random
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import _jsonl, build  # noqa: E402
from teacher import fit, load_cache, predict  # noqa: E402


def already_staged():
    out = set()
    for d in os.listdir("ml/data"):
        m = f"ml/data/{d}/map.json"
        if d.startswith("active") and os.path.exists(m):
            out |= set(json.load(open(m)).values())
    return out


def main(mode, out, n):
    rows = build()
    cache = load_cache()
    have = [r for r in rows if r["path"] in cache]
    heads = fit(have, np.stack([cache[r["path"]] for r in have]))
    staged = already_staged()
    pool = [r for r in have if not r["trusted"] and r["path"] not in staged]
    p = predict(heads, np.stack([cache[r["path"]] for r in pool]))
    idx = {r["path"]: i for i, r in enumerate(pool)}
    rng = random.Random(0)
    if mode == "nude_neg":
        groups = {r["id"]: r["group"] for f in ("labels_train", "labels_boxes")
                  for r in _jsonl(f"ml/data/openimages/{f}.jsonl") if "group" in r}
        swim = {f"ml/data/openimages/img_train/{i}.jpg" for i, g in groups.items() if g in ("woman_swim", "man_swim")}
        cgrp = {r["path"]: r["group"] for r in _jsonl("ml/data/commons/labels.jsonl")}
        cand = [r for r in pool if r["path"] in swim or cgrp.get(r["path"]) in ("bikini", "topless_men")]
        cand.sort(key=lambda r: -p["t_nude"][idx[r["path"]]])
        k = int(n * 0.8)
        rest = cand[k:]
        rng.shuffle(rest)
        pick = cand[:k] + rest[:n - k]
        print(f"pool {len(cand)}, picked {len(pick)}; nude score of the top-k cut: "
              f"{p['t_nude'][idx[cand[min(k, len(cand)) - 1]['path']]]:.3f}")
    else:
        def unc(r):
            i = idx[r["path"]]
            return min(abs(p[t][i] - 0.5) for t in ("t_reveal", "t_casual", "t_manpart"))
        cand = sorted(pool, key=unc)
        pick = cand[:n]
        print(f"pool {len(pool)}, picked {len(pick)}, max distance from 0.5: {unc(pick[-1]):.3f}")
    os.makedirs(f"{out}/img", exist_ok=True)
    amap = {}
    for r in pick:
        i = os.path.basename(r["path"]).rsplit(".", 1)[0][:60]
        while i in amap:
            i += "_"
        amap[i] = r["path"]
        shutil.copyfile(r["path"], f"{out}/img/{i}.jpg")
    json.dump(amap, open(f"{out}/map.json", "w"), indent=0)
    from collections import Counter
    print(Counter(r["src"] for r in pick))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
