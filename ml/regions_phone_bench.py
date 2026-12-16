"""PhotoRegions on the recollected phone screens (app_bench/cells_phone2, Antigravity boxes).

Separates PhotoRegions' own errors (merges, splits) from the cell map's: the same screens run through PhotoRegions
fed by a perfect cell mask built from the true boxes ("oracle") and by a cell-map model's mask ("model").
PhotoRegions is not trained, so the phone TRAIN screens are its dev set; the held-out phonetest screens are only
for the final report.

    python ml/regions_phone_bench.py [--part dev|test] [--model ml/out/cellmap_ph2b] [--thr 0.15] [--draw DIR]

Model masks are cached in ml/out/regions_phone_cache/ (they do not depend on PhotoRegions).
"""
import argparse
import collections
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.abspath("ml"))
sys.path.insert(0, os.path.abspath("apps/android-spike/tools"))
import cellmap as cm  # noqa: E402
import region_bench as rb  # noqa: E402
from photo_regions import find_regions  # noqa: E402

CACHE = "ml/out/regions_phone_cache"


def model_masks(model_dir, thr, rows):
    import torch
    tag = f"{os.path.basename(model_dir.rstrip('/'))}_{thr}"
    os.makedirs(CACHE, exist_ok=True)
    out, model = {}, None
    for row in rows:
        f = f"{CACHE}/{tag}_{row[0].replace('/', '_').replace(':', '')}.npy"
        if os.path.exists(f):
            out[row[0]] = np.load(f); continue
        if model is None:
            ck = torch.load(f"{model_dir}/best.pt", map_location="cpu")
            cm.set_down(ck.get("down", 8))
            model = cm.CellNet(tuple(ck.get("widths", (16, 32, 40))), down=cm.DOWN); model.load_state_dict(ck["model"]); model.eval()
        full = np.asarray(Image.open(row[0]).convert("RGB"))
        m = cm.model_cell_mask(model, full, cm.content_of(full.shape[1], full.shape[0]), thr)
        np.save(f, m); out[row[0]] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="dev", choices=["dev", "test"])
    ap.add_argument("--model", default="ml/out/cellmap_ph2b")
    ap.add_argument("--thr", type=float, default=0.15)
    ap.add_argument("--draw", default="")
    ap.add_argument("--only", default="", help="finders to run: oracle,model (default both)")
    a = ap.parse_args()
    rows = cm.phone2_rows("train" if a.part == "dev" else "test")
    finders = a.only.split(",") if a.only else ["oracle", "model"]
    masks = model_masks(a.model, a.thr, rows) if "model" in finders else {}
    recs = {k: [] for k in finders}; screens = {k: [] for k in finders}
    t0 = time.time()
    for row in rows:
        full = np.asarray(Image.open(row[0]).convert("RGB"))
        H, W = full.shape[:2]
        content = cm.content_of(W, H)
        boxes = [b for b in row[1] + row[2] if b[2] - b[0] >= 128 and b[3] - b[1] >= 128]
        ign = list(row[3])
        for k in finders:
            mask = cm.oracle_cell_mask(full, content, boxes) if k == "oracle" else masks[row[0]]
            ts = time.perf_counter()
            regs = find_regions(full, content, mask)
            ms = (time.perf_counter() - ts) * 1000
            sr = rb.score_screen(boxes, regs, full)
            app = row[4].replace("phone:", "")
            for r in sr:
                r.update(file=row[0], app=app)
            recs[k] += sr
            screens[k].append({"file": row[0], "app": app, "regions": len(regs), "ms": ms, "regs": regs,
                               "extra": rb.extra_area(boxes + ign, regs, H, W)})
            bad = [r for r in sr if r["merged"] or r["split"] or r["iou"] < 0.7]
            if a.draw and bad:
                d = f"{a.draw}/{k}"; os.makedirs(d, exist_ok=True)
                im = Image.fromarray(full); dr = ImageDraw.Draw(im)
                for p in boxes:
                    dr.rectangle(p, outline=(0, 90, 255), width=6)
                for r in regs:
                    dr.rectangle(r, outline=(0, 220, 0), width=10)
                for r in bad:
                    dr.rectangle(r["photo"], outline=(255, 0, 0), width=4)
                im.thumbnail((540, 1230))
                im.save(f"{d}/{app}_{os.path.basename(row[0]).rsplit('.', 1)[0]}.jpg", quality=80)
    print(f"{a.part}: {len(rows)} screens, {sum(len(r[1]) for r in rows)} photo boxes ({time.time() - t0:.0f}s)")
    keys = ["photos", "iou>=0.7", "merged", "split", "missed(<50%)", "content_miss", "extra_area", "regions_per_screen"]
    print(f"  {'':22s}" + "".join(f"{x[:12]:>13s}" for x in keys))
    for k in finders:
        groups = [("ALL", recs[k], screens[k])]
        apps = sorted({s["app"] for s in screens[k]})
        groups += [(f"  {ap_}", [r for r in recs[k] if r["app"] == ap_], [s for s in screens[k] if s["app"] == ap_])
                   for ap_ in apps]
        for name, rr, ss in groups:
            m = rb.aggregate(rr, ss)
            m["missed(<50%)"] = sum(r["cov"] < 0.5 for r in rr)
            print(f"  {(k + ' ' + name)[:22]:22s}" + "".join(
                f"{m[x]:13.3f}" if isinstance(m[x], float) else f"{m[x]:13d}" for x in keys))
    c = collections.Counter()
    for k in finders:
        for r in recs[k]:
            c[(k, "merged")] += r["merged"]; c[(k, "split")] += r["split"]
    print(dict(c))


if __name__ == "__main__":
    main()
