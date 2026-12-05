"""Pick training images for Claude labels under guide v5 (docs/labeling-guide.md): the cases v5 added that
old labels get wrong. Implied nudity (topless covered by hands or hair, nude from behind, body paint),
small but recognizable women (crowds, wide shots: the old 1/6 bar labeled them "no woman") and
sexualized drawings (count for nudity and the strong zones only).

    ml/.venv/Scripts/python ml/pick_v5.py ml/data/zones_claude5 600

Same output as pick_zones.py (<out>/pool.jsonl {id, path, why}, <out>/batchNN.txt "id<TAB>abs path"),
labeled with two independent agent votes (full guide v5 answers) and read by dataset.zone_votes.
All training rows are candidates, including rows labeled "no woman" and no-person negatives: that is
where small women and drawings hide. Girls are not queried for (no minor-targeted picks).
"""
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import build, ZONE_DIRS  # noqa: E402
from pick_zones import BATCH, text_emb  # noqa: E402

QUERIES = {
    "implied": ["a photo of a topless woman covering her breasts with her hands",
                "a photo of a nude woman seen from behind",
                "a photo of a naked woman covered only by a bed sheet",
                "a photo of a woman wearing only body paint"],
    "small": ["a wide photo of a crowded street with many small people",
              "a wide shot of a beach with many people far away",
              "a group photo of many women standing far from the camera",
              "a photo of a stage with a small woman performing"],
    "drawn": ["an anime illustration of a woman in a bikini",
              "a cartoon drawing of a woman in lingerie",
              "a digital painting of a nude woman",
              "a comic book drawing of a woman in a revealing outfit"],
}
SHARE = {"implied": 0.4, "small": 0.3, "drawn": 0.3}


def main():
    out, n = sys.argv[1], int(sys.argv[2])
    os.makedirs(out, exist_ok=True)
    done = set()
    for d in ZONE_DIRS + (out,):  # never re-pick an image another Claude pool already labeled
        if os.path.exists(f"{d}/pool.jsonl"):
            done |= {json.loads(l)["path"] for l in open(f"{d}/pool.jsonl", encoding="utf-8")}
    rows = [r for r in build() if r["path"] not in done]
    z = np.load("ml/out/emb_siglip.npz")
    idx = {p: i for i, p in enumerate(z["paths"])}
    rows_e = [r for r in rows if r["path"] in idx]
    E = z["emb"][[idx[r["path"]] for r in rows_e]].astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    print(f"rows {len(rows)}, with embeddings {len(rows_e)}")
    picked, why = [], {}
    for tag, qs in QUERIES.items():
        s = (E @ text_emb(qs).T).max(1)
        k = int(n * SHARE[tag])
        for i in np.argsort(-s):
            if k <= 0:
                break
            p = rows_e[i]["path"]
            if p not in why:
                why[p] = tag
                picked.append(p)
                k -= 1
    start = len([1 for _ in open(f"{out}/pool.jsonl", encoding="utf-8")]) if os.path.exists(f"{out}/pool.jsonl") else 0
    new = [dict(id=f"v{start + k:05d}", path=p, why=why[p]) for k, p in enumerate(picked)]
    with open(f"{out}/pool.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in new)
    nb = len([f for f in os.listdir(out) if f.startswith("batch")])
    for b in range(0, len(new), BATCH):
        with open(f"{out}/batch{nb + b // BATCH:02d}.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(f"{r['id']}\t{os.path.abspath(r['path'])}\n" for r in new[b:b + BATCH]))
    print(len(new), "picked:", Counter(why.values()), "batches", (len(new) + BATCH - 1) // BATCH)


if __name__ == "__main__":
    main()
