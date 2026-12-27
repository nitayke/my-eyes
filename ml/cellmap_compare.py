"""Compare cell maps by the regions the app would get (PhotoRegions fed by each map), on all real test sets.
Photos cut by the screen edge to a strip (< 200 px on one side, touching the content edge) are counted apart: even a
perfect map (`oracle`) loses them inside PhotoRegions, so they say nothing about the map.

    ml/.venv/Scripts/python ml/cellmap_compare.py phonetest,watest,test,mvtest cellmap_ph2b_d4@0.2 cellmap_ph5_last@0.4
"""
import collections
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path[:0] = ["ml", "apps/android-spike/tools"]
import cellmap as cm  # noqa: E402
import region_bench as rb  # noqa: E402
from photo_regions import find_regions  # noqa: E402

cm.set_down(4); torch.set_num_threads(2)


def net(d):
    return cm.from_ck(torch.load(d if d.endswith(".pt") else f"ml/out/{d}/best.pt", map_location="cpu"))


specs = [(s, *s.split("@")) for s in sys.argv[2:]]
nets = {n: net(n) for _, n, _ in specs}
for part in sys.argv[1].split(","):
    R = collections.defaultdict(list); E = collections.defaultdict(list); N = collections.defaultdict(list)
    for row in cm.list_rows(part):
        full = np.asarray(Image.open(row[0]).convert("RGB")); H, W = full.shape[:2]
        c = cm.content_of(W, H)
        if row[4] == "mv":
            c = (c[0], c[1], c[2], H - cm.black_bottom(row[0]))
        l, t, r, b = c
        boxes = [x for x in row[1] + row[2] if x[2] - x[0] >= 128 and x[3] - x[1] >= 128]; ign = list(row[3])
        if row[4] == "web":
            gray = np.asarray(Image.fromarray(full).convert("L"), dtype=np.int16)
            empty = [x for x in boxes if cm._empty_box(gray, x)]; ign += empty
            boxes = [x for x in rb._dedupe(boxes) if x not in empty and rb.photographic(full, x)]
        sub = np.ascontiguousarray(full[t:b:4, l:r:4][: (b - t) // 4, : (r - l) // 4])
        gh, gw = sub.shape[0] // 8, sub.shape[1] // 8
        P = {n: cm.predict(m, sub).max(0)[:gh, :gw] for n, m in nets.items()}
        for s, n, th in [("oracle", None, 0)] + specs:
            regs = find_regions(full, c, cm.oracle_cell_mask(full, c, boxes) if n is None else P[n] >= float(th))
            for x in rb.score_screen(boxes, regs, full):
                p = x["photo"]
                x["strip"] = min(p[2] - p[0], min(p[3], b) - max(p[1], t)) < 200 and (p[1] <= t + 8 or p[3] >= b - 8)
                x["id"] = (os.path.basename(row[0]), tuple(p))
                x["asked"] = max(p[2] - p[0], p[3] - p[1]) > .234 * W  # larger than 92 dp: smaller pictures the app never sends to the model
                R[s].append(x)
            E[s].append(rb.extra_area(boxes + ign, regs, H, W)); N[s].append(len(regs))
    base = np.array(E[specs[0][0]], float)
    for s in R:
        x = R[s]; e = np.array(E[s], float); rng = np.random.default_rng(0)
        d = [(e - base)[rng.integers(len(e), size=len(e))].mean() * 100 for _ in range(1000)]
        print(f"{part:9} {s:24} photos {len(x)} missed {sum(v['cov'] < .5 and not v['strip'] for v in x):3d} (over 92 dp {sum(v['cov'] < .5 and not v['strip'] and v['asked'] for v in x)}) "
              f"(+{sum(v['cov'] < .5 and v['strip'] for v in x)} strips) iou>=.7 {np.mean([v['iou'] >= .7 for v in x]):.3f} "
              f"merged {np.mean([v['merged'] for v in x]):.3f} split {np.mean([v['split'] for v in x]):.3f} "
              f"extra {e.mean():.3f} (vs first {np.mean(e - base) * 100:+.1f} [{np.percentile(d, 2.5):+.1f},{np.percentile(d, 97.5):+.1f}]) "
              f"regions {np.mean(N[s]):.2f}", flush=True)
        if part in ("phonetest", "watest"):
            print("          ", [v["id"] for v in x if v["cov"] < .5 and not v["strip"]][:6])
