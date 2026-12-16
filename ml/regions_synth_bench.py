"""PhotoRegions in model mode on synthetic phone screens with exact photo boxes (no private data needed).

Why: on real phone screens PhotoRegions about doubles the cell map's own extra area (mask as cells 11-12% ->
rectangles 21-22%, RESULTS.md 14 Dec 2026), and even a perfect map leaves merges and splits. This bench measures that
step (cell mask -> rectangles) anywhere: screens come from ml/cellmap_synth.py (Open Images photos in generated app
UIs), regenerated from their seeds, so nothing large is stored. Test screens use only the held-out sixth of the photo
pool (cellmap_synth._held_out); the CPU cell map trained here sees only the other photos.

    python ml/regions_synth_bench.py make  [--n-train 1500] [--seed 0]     # 1/8-scale train screens for the map
    python ml/regions_synth_bench.py train [--epochs 12]                   # a CPU CellNet on them (~minutes)
    python ml/regions_synth_bench.py eval  [--n 200] [--thr 0.15] [--model ml/out/regions_synth/map]
                                           [--cellmap ml/out/cellmap_ph2b] [--draw DIR]

Finders: "oracle" (perfect cell mask from the true boxes), "model" (the CPU map trained here, or --cellmap: a real
cell-map checkpoint, e.g. ph2b), and for each the mask's own extra area ("cells": every mask cell as a box), i.e.
what a perfect mask -> rectangles step could reach. Synthetic screens are easier than real ones: compare rule
changes here, then confirm on real screens with ml/regions_phone_bench.py and ml/cellmap.py regions.
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "apps", "android-spike", "tools"))
import cellmap as cm  # noqa: E402
import cellmap_synth as cs  # noqa: E402
import region_bench as rb  # noqa: E402

OUT = "ml/out/regions_synth"
LINUX_FONTS = {  # cellmap_synth draws with Windows fonts; elsewhere use these (same scripts, glyphs differ)
    "arial.ttf": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "arialbd.ttf": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
}


def setup_synth(part):
    """Photo pool split like cellmap_synth --part (held-out sixth for test), sorted so seeds are reproducible."""
    if not os.path.isdir(cs.F):
        cs.F = ""
        cs.SCRIPTS = {k: (LINUX_FONTS["arial.ttf"], chars) for k, (_, chars) in cs.SCRIPTS.items()}
        heb = "/usr/share/fonts/truetype/noto/NotoSansHebrew-Regular.ttf"
        ara = "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf"
        if os.path.exists(heb):
            cs.SCRIPTS["hebrew"] = (heb, cs.SCRIPTS["hebrew"][1])
        if os.path.exists(ara):
            cs.SCRIPTS["arabic"] = (ara, cs.SCRIPTS["arabic"][1])
        _font = cs.font

        def font(script, size, bold=False):
            if bold and script in ("latin", "cyrillic", "greek"):
                return _font_path(LINUX_FONTS["arialbd.ttf"], size)
            return _font(script, size, False)
        cs.font = font
    pool = sorted(glob.glob("ml/data/openimages/img/*.jpg") + glob.glob("ml/data/openimages/img_neg/*.jpg")
                  + glob.glob("ml/data/openimages/img_train/*.jpg"))
    cs.POOL = [p for p in pool if cs._held_out(p) == (part == "test")]
    cs.CUTS = []
    if len(cs.POOL) < 50:
        raise SystemExit(f"photo pool has {len(cs.POOL)} images for {part}: run ml/fetch_negatives.py 1500 first")


_fp = {}


def _font_path(path, size):
    from PIL import ImageFont
    if (path, size) not in _fp:
        _fp[(path, size)] = ImageFont.truetype(path, size)
    return _fp[(path, size)]


def screen(seed):
    """One synthetic screen: full RGB, content rect, true photo boxes (>= 128 px, visible part), ignore boxes,
    1/8 image and masks (for map training)."""
    rng = random.Random(seed)
    s = cs.Screen(rng, dark=rng.random() < 0.65)
    s.render()
    m = cs.masks_of(s)
    full = np.asarray(s.im)
    top = s.covers[-2][3]                      # status bar bottom, nav bar top (render() appends them last)
    bot = s.covers[-1][1]
    content = (0, top, cs.W, bot)
    boxes = []
    for k in range(1, len(s.tags) + 1):
        ys, xs = np.nonzero(s.inst == k)
        if not len(ys):
            continue
        b = (int(xs.min()) * cs.DOWN, int(ys.min()) * cs.DOWN, (int(xs.max()) + 1) * cs.DOWN, (int(ys.max()) + 1) * cs.DOWN)
        if b[2] - b[0] >= 128 and b[3] - b[1] >= 128:
            boxes.append(b)
    return full, content, boxes, list(s.ignore), full[::cs.DOWN, ::cs.DOWN].copy(), m


def cmd_make(a):
    setup_synth("train")
    n = a.n_train
    imgs = np.zeros((n, cs.H // cs.DOWN, cs.W // cs.DOWN, 3), np.uint8)
    masks = np.zeros((n, 3, cs.H // cs.DOWN, cs.W // cs.DOWN), np.uint8)
    t0 = time.time()
    for i in range(n):
        _, _, _, _, imgs[i], masks[i] = screen(a.seed * 1_000_003 + i)
        if i % 250 == 249:
            print(f"{i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f"{OUT}/train_{a.seed}.npz", imgs=imgs, masks=masks)
    print("pool", len(cs.POOL), "train screens", n, f"{time.time() - t0:.0f}s")


def cmd_train(a):
    torch.manual_seed(0)
    torch.set_num_threads(os.cpu_count() or 4)
    z = [np.load(f) for f in sorted(glob.glob(f"{OUT}/train_*.npz"))]
    if not z:
        raise SystemExit("no train screens: run make first")
    imgs, masks = np.concatenate([x["imgs"] for x in z]), np.concatenate([x["masks"] for x in z])
    ds = cm.TrainSet([], n=a.per_epoch, seed=0, synth=(imgs, masks), synth_p=1.0)
    dl = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)
    model = cm.CellNet()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=a.epochs * len(dl), pct_start=0.1)
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0
        for x, t in dl:
            loss = cm.masked_loss(model(x), t)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        print(f"ep {ep:2d} loss {tot / len(dl):.4f} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(f"{OUT}/map", exist_ok=True)
    torch.save({"model": model.state_dict(), "ep": a.epochs - 1, "widths": [16, 32, 40]}, f"{OUT}/map/best.pt")


def load_map(d):
    ck = torch.load(f"{d}/best.pt", map_location="cpu")
    m = cm.CellNet(tuple(ck.get("widths", (16, 32, 40))))
    m.load_state_dict(ck["model"])
    return m.eval()


def cell_boxes(mask, content):
    l, t = content[:2]
    c = cm.CELL
    return [(l + x * c, t + y * c, l + (x + 1) * c, t + (y + 1) * c) for y, x in zip(*np.nonzero(mask))]


def cmd_eval(a):
    from photo_regions import find_regions
    setup_synth("test")
    finders = a.only.split(",")
    model = load_map(a.cellmap or a.model) if "model" in finders else None
    recs = {k: [] for k in finders}; screens = {k: [] for k in finders}; cell_extra = {k: [] for k in finders}
    t0 = time.time()
    for i in range(a.n):
        full, content, boxes, ign, _, _ = screen(10_000_019 * (a.seed + 1) + i)
        H, W = full.shape[:2]
        for k in finders:
            mask = (cm.oracle_cell_mask(full, content, boxes) if k == "oracle"
                    else cm.model_cell_mask(model, full, content, a.thr))
            ts = time.perf_counter()
            regs = find_regions(full, content, mask)
            ms = (time.perf_counter() - ts) * 1000
            sr = rb.score_screen(boxes, regs, full)
            recs[k] += sr
            screens[k].append({"regions": len(regs), "ms": ms, "extra": rb.extra_area(boxes + ign, regs, H, W)})
            cell_extra[k].append(rb.extra_area(boxes + ign, cell_boxes(mask, content), H, W))
            if a.draw and any(r["merged"] or r["split"] or r["iou"] < 0.7 or r["cov"] < 0.5 for r in sr):
                from PIL import Image, ImageDraw
                os.makedirs(f"{a.draw}/{k}", exist_ok=True)
                im = Image.fromarray(full); d = ImageDraw.Draw(im)
                for b in cell_boxes(mask, content):
                    d.rectangle(b, outline=(255, 200, 0), width=2)
                for p in boxes:
                    d.rectangle(p, outline=(0, 90, 255), width=6)
                for r in regs:
                    d.rectangle(r, outline=(0, 220, 0), width=8)
                im.thumbnail((540, 1200))
                im.save(f"{a.draw}/{k}/{i:03d}.jpg", quality=80)
    print(f"{a.n} test screens, {sum(len(screens[finders[0]]) and 1 for _ in [0])} pool {len(cs.POOL)}, "
          f"{len(recs[finders[0]])} photos ({time.time() - t0:.0f}s)")
    keys = ["iou>=0.7", "merged", "split", "missed(<50%)", "content_miss", "extra_area", "regions_per_screen"]
    print(f"  {'':10s}" + "".join(f"{x[:12]:>13s}" for x in keys) + f"{'cells_extra':>13s}")
    res = {}
    for k in finders:
        m = rb.aggregate(recs[k], screens[k])
        m["missed(<50%)"] = sum(r["cov"] < 0.5 for r in recs[k])
        m["cells_extra"] = float(np.mean(cell_extra[k]))
        res[k] = m
        print(f"  {k:10s}" + "".join(f"{m[x]:13.3f}" if isinstance(m[x], float) else f"{m[x]:13d}" for x in keys)
              + f"{m['cells_extra']:13.3f}")
    if a.json:
        json.dump(res, open(a.json, "w", newline="\n"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make"); p.add_argument("--n-train", type=int, default=1500); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("train"); p.add_argument("--epochs", type=int, default=12); p.add_argument("--per-epoch", type=int, default=2400)
    p = sub.add_parser("eval")
    p.add_argument("--n", type=int, default=200); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--thr", type=float, default=0.15); p.add_argument("--only", default="oracle,model")
    p.add_argument("--model", default=f"{OUT}/map"); p.add_argument("--cellmap", default="")
    p.add_argument("--draw", default=""); p.add_argument("--json", default="")
    a = ap.parse_args()
    {"make": cmd_make, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
