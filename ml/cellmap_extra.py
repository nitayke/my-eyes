"""Where does the photo-cell map's extra area come from? (error analysis, 7 Dec 2026)

For every test screen, PhotoRegions is fed three cell masks and the extra area (screen share inside regions but
outside every labeled photo / ignore box, ml/region_bench.extra_area) is split by source:
  oracle50  cells >= 50% covered by a labeled photo: what a perfect cell model gives (grid + box floor)
  oracleany cells touched by a labeled photo at all
  model     the trained model at a dev threshold
Model extra is split into: raw false cells (before PhotoRegions), false cells next to a true photo cell (halo)
vs far from any (isolated), and region area in regions that cover no photo at all (phantom regions).

Usage: ml/.venv/Scripts/python ml/cellmap_extra.py <model_out_dir> <thr> [--draw N]
       ml/.venv/Scripts/python ml/cellmap_extra.py sweep <model_out_dir> dev|test 0.02,0.05,0.1
Writes <out>/extra_<thr>.json and, with --draw, the N worst screens to <out>/extra_worst/.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cellmap as C  # noqa: E402

sys.path.insert(0, os.path.abspath("apps/android-spike/tools"))
import region_bench as rb  # noqa: E402
from photo_regions import find_regions  # noqa: E402

CELL = C.DOWN * C.STRIDE  # 32 px


def px_mask(boxes, h, w):
    """8 px raster of boxes over the whole screen (same grid as region_bench.extra_area)."""
    m = np.zeros((h // 8 + 1, w // 8 + 1), bool)
    for b in boxes:
        m[max(b[1], 0) // 8:(b[3] + 7) // 8, max(b[0], 0) // 8:(b[2] + 7) // 8] = True
    return m


def cell_cover(boxes, content, gh, gw):
    """Share of each content cell covered by the union of boxes."""
    l, t = content[0], content[1]
    m = np.zeros((gh * 4, gw * 4), bool)  # 8 px sub-cells
    for b in boxes:
        x0, y0 = (b[0] - l) // 8, (b[1] - t) // 8
        x1, y1 = -(-(b[2] - l) // 8), -(-(b[3] - t) // 8)
        m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    return m.reshape(gh, 4, gw, 4).mean((1, 3))


def neighbours(m):
    p = np.pad(m, 1)
    out = np.zeros_like(m)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= p[dy:dy + m.shape[0], dx:dx + m.shape[1]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("thr", type=float)
    ap.add_argument("--draw", type=int, default=0)
    a = ap.parse_args()
    ck = torch.load(f"{a.out}/best.pt")
    model = C.CellNet(tuple(ck.get("widths", (16, 32, 40)))); model.load_state_dict(ck["model"]); model.eval()
    recs = []
    for row in C.list_rows("test"):
        full = np.asarray(Image.open(row[0]).convert("RGB"))
        H, W = full.shape[:2]
        content = C.content_of(W, H)
        gray = np.asarray(Image.fromarray(full).convert("L"), dtype=np.int16)
        boxes = [b for b in row[1] + row[2] if b[2] - b[0] >= 128 and b[3] - b[1] >= 128]
        small = [b for b in row[1] + row[2] if b not in boxes]
        ign = list(row[3]) + small
        if row[4] == "web":
            empty = [b for b in boxes if C._empty_box(gray, b)]
            ign += empty
            boxes = [b for b in rb._dedupe(boxes) if b not in empty and rb.photographic(full, b)]
        mm = C.model_cell_mask(model, full, content, a.thr)
        gh, gw = mm.shape
        cov = cell_cover(boxes, content, gh, gw)
        icov = cell_cover(ign, content, gh, gw)
        masks = {"oracle50": cov >= 0.5, "oracleany": cov > 0, "model": mm}
        truth = px_mask(boxes + ign, H, W)
        denom = truth.size
        r = {"app": row[4], "file": os.path.basename(row[0]), "group": "apps" if row[4].startswith("app:") else "web",
             "photos": len(boxes)}
        regs_by = {}
        for k, m in masks.items():
            regs = find_regions(full, content, m) if m.any() else []
            regs_by[k] = regs
            r[f"extra_{k}"] = rb.extra_area(boxes + ign, regs, H, W)
        # model false cells before PhotoRegions: no photo and no ignore in the cell
        false = mm & (cov == 0) & (icov == 0)
        halo = false & neighbours(cov > 0)
        r["raw_false"] = float(false.sum()) * CELL * CELL / 64 / denom
        r["raw_halo"] = float(halo.sum()) * CELL * CELL / 64 / denom
        r["raw_isolated"] = r["raw_false"] - r["raw_halo"]
        # phantom regions: cover (almost) no labeled photo / ignore
        ph = [g for g in regs_by["model"] if px_mask([g], H, W)[truth].sum() < 0.1 * px_mask([g], H, W).sum()]
        r["phantom"] = rb.extra_area(boxes + ign, ph, H, W)
        r["phantom_n"] = len(ph)
        r["regions"] = len(regs_by["model"])
        recs.append(r)
        r["_draw"] = (row[0], content, mm, cov, icov, regs_by["model"], boxes, ign)
    keys = ["extra_oracle50", "extra_oracleany", "extra_model", "raw_false", "raw_halo", "raw_isolated", "phantom"]
    res = {}
    for g in ("apps", "web"):
        rr = [r for r in recs if r["group"] == g]
        res[g] = {k: float(np.mean([r[k] for r in rr])) for k in keys}
        res[g]["screens"] = len(rr)
        print(f"== {g} ({len(rr)} screens)  " + "  ".join(f"{k} {res[g][k]:.3f}" for k in keys))
        by = collections.defaultdict(list)
        for r in rr:
            by[r["app"]].append(r)
        for app, xs in sorted(by.items(), key=lambda kv: -np.mean([r["extra_model"] for r in kv[1]])):
            print(f"   {app:22s} n={len(xs):3d}  " + "  ".join(f"{k[6:] if k.startswith('extra_') else k} "
                                                          f"{np.mean([r[k] for r in xs]):.3f}" for k in keys))
    json.dump({"thr": a.thr, "summary": res, "screens": [{k: v for k, v in r.items() if k != "_draw"} for r in recs]},
              open(f"{a.out}/extra_{a.thr}.json", "w", newline="\n"), indent=1)
    if a.draw:
        d = f"{a.out}/extra_worst"; os.makedirs(d, exist_ok=True)
        for r in sorted(recs, key=lambda r: -(r["extra_model"] - r["extra_oracle50"]))[:a.draw]:
            path, content, mm, cov, icov, regs, boxes, ign = r["_draw"]
            im = Image.open(path).convert("RGB")
            ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
            l, t = content[0], content[1]
            for i, j in zip(*np.nonzero(mm & (cov == 0) & (icov == 0))):
                od.rectangle((l + j * CELL, t + i * CELL, l + (j + 1) * CELL - 1, t + (i + 1) * CELL - 1),
                             fill=(255, 0, 0, 90))
            im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
            dr = ImageDraw.Draw(im)
            for b in boxes:
                dr.rectangle(b, outline=(0, 90, 255), width=6)
            for b in ign:
                dr.rectangle(b, outline=(150, 150, 150), width=4)
            for g in regs:
                dr.rectangle(g, outline=(0, 200, 0), width=8)
            im.thumbnail((540, 1230))
            im.save(f"{d}/{r['extra_model'] - r['extra_oracle50']:.2f}_{r['app'].replace('app:', '')}_"
                    f"{r['file'].rsplit('.', 1)[0]}.jpg", quality=80)



def sweep(out, part, thrs):
    """Region-level misses vs extra area per threshold (decide on dev). Prediction once per screen."""
    ck = torch.load(f"{out}/best.pt")
    model = C.CellNet(tuple(ck.get("widths", (16, 32, 40)))); model.load_state_dict(ck["model"]); model.eval()
    acc = {(g, t): ([], []) for g in ("apps", "web") for t in thrs}
    for row in C.list_rows(part):
        full = np.asarray(Image.open(row[0]).convert("RGB"))
        H, W = full.shape[:2]
        content = C.content_of(W, H)
        gray = np.asarray(Image.fromarray(full).convert("L"), dtype=np.int16)
        boxes = [b for b in row[1] + row[2] if b[2] - b[0] >= 128 and b[3] - b[1] >= 128]
        ign = list(row[3]) + [b for b in row[1] + row[2] if b not in boxes]
        if row[4] == "web":
            empty = [b for b in boxes if C._empty_box(gray, b)]
            ign += empty
            boxes = [b for b in rb._dedupe(boxes) if b not in empty and rb.photographic(full, b)]
        l, t, r, b = content
        sub = np.ascontiguousarray(full[t:b:C.DOWN, l:r:C.DOWN][: (b - t) // C.DOWN, : (r - l) // C.DOWN])
        p = C.predict(model, sub)
        gh, gw = sub.shape[0] // C.STRIDE, sub.shape[1] // C.STRIDE
        p = np.maximum(p[0], p[1])[:gh, :gw]
        g = "apps" if row[4].startswith("app:") else "web"
        for th in thrs:
            m = p >= th
            regs = find_regions(full, content, m) if m.any() else []
            acc[(g, th)][0].extend(rb.score_screen(boxes, regs, full))
            acc[(g, th)][1].append(rb.extra_area(boxes + ign, regs, H, W))
    for g in ("apps", "web"):
        print(f"== {part} / {g}")
        for th in thrs:
            recs, ex = acc[(g, th)]
            n = max(1, len(recs))
            print(f"  thr {th:.3f}  photos {len(recs):4d}  missed(<50%) {sum(r['ccov'] < 0.5 for r in recs):3d}  "
                  f"content<90% {sum(r['ccov'] < 0.9 for r in recs) / n:.3f}  extra {np.mean(ex):.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "sweep":  # sweep <out> <dev|test> <thr,thr,...>
        sweep(sys.argv[2], sys.argv[3], [float(v) for v in sys.argv[4].split(",")])
    else:
        main()
