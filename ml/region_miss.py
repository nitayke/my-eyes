"""Why does the student miss nudity inside phone layouts: the REGION or the MODEL?

nude_screen_test (ml/make_screen_test.py) is built deterministically, so the true box of the test photo
inside each layout can be rebuilt here (checked against the saved jpg). Each layout is upscaled to a
1080 px wide "screen" (the Redmi 13 width that PhotoRegions' constants are tuned for), then scored four ways:

  whole  : the whole layout as one input (what the old report measured)
  app    : PhotoRegions.find_regions + max over regions (+ 4 corner tiles for regions >= 533 px), like the app
  oracle : the true photo box only (perfect region finder)
  clean  : the original photo before it was pasted (model ceiling)

Region quality per layout: best IoU of a region with the true box, how much of the box that region covers,
and how much of that region the photo fills ("merged" = photo < 50% of its region, "cut" = region covers
< 80% of the photo, "none" = no region touches it).

Miss attribution at a fixed threshold t (the one that keeps 98% recall on the CLEAN photos of this part):
  model  : clean photo already below t
  size   : clean >= t, oracle crop < t (the photo is too small / downscaled in the layout)
  region : oracle >= t, app < t (a perfect box would have caught it)

    ml/.venv/Scripts/python ml/region_miss.py ml/out/student_v6z/out/best.pt@large [--part dev]
"""
import argparse
import json
import os
import random
import sys
import zlib
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "apps", "android-spike", "tools")))
import make_screen_test as mst  # noqa: E402
import photo_regions as pr  # noqa: E402
from dataset import TARGETS, nude_screen_test  # noqa: E402
from exp0_eval import auc_ci  # noqa: E402
from train_student import HEB, FONT, letterbox, to_tensor  # noqa: E402,F401

NI = TARGETS.index("t_nude")
SCREEN_W = 1080
SUBTILE_MIN_SIDE, SUBTILE_FRAC, MAX_CLASSIFY = 533, 0.6, 12   # FilterService.kt


def rebuild(src, fillers):
    """Re-run make_screen_test for one source photo; returns (layout image, true box in its coords)."""
    h = zlib.crc32(src.encode())
    rng = random.Random(h)
    layout = ("post", "grid3", "grid2", "article")[h % 4]
    im = Image.open(src).convert("RGB")
    if layout == "post":
        w0, h0 = im.size
        st = rng.getstate()
        rng.random()
        top = int(h0 * rng.uniform(0.05, 0.25))
        rng.uniform(0.05, 0.3)
        side = int(w0 * rng.uniform(0, 0.08))
        rng.setstate(st)
        out = mst.fake_screen(im, rng)
        box = (side, top, side + w0, top + h0)
    elif layout in ("grid3", "grid2"):
        k = 3 if layout == "grid3" else 2
        st = rng.getstate()
        spot = rng.randrange(k * k)
        rng.setstate(st)
        out = mst.grid(im, k, fillers, rng)
        cell = mst.W // k
        box = ((spot % k) * cell + 2, (spot // k) * cell + 2, (spot % k) * cell + cell - 2, (spot // k) * cell + cell - 2)
    else:
        st = rng.getstate()
        rng.random()
        f = rng.uniform(0.35, 0.55)
        pw = int(mst.W * f)
        ph = min(int(pw * im.height / im.width), mst.H - 120)
        pw = int(ph * im.width / im.height)
        x = rng.choice([16, mst.W - pw - 16])
        y = rng.randrange(60, max(61, mst.H - ph - 40))
        rng.setstate(st)
        out = mst.article(im, rng)
        box = (x, y, x + pw, y + ph)
    s = 1.0
    if out.width > 720 or out.height > 960:
        w1 = out.width
        out.thumbnail((720, 960))
        s = out.width / w1
    return layout, out, tuple(int(round(v * s)) for v in box)


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a):
    return (a[2] - a[0]) * (a[3] - a[1])


def region_quality(regions, box):
    best = max(regions, key=lambda r: inter(r, box), default=None)
    if best is None or inter(best, box) == 0:
        return dict(kind="none", iou=0.0, cover=0.0, fill=0.0)
    i = inter(best, box)
    iou = i / (area(best) + area(box) - i)
    cover, fill = i / area(box), i / area(best)
    kind = "cut" if cover < 0.8 else "merged" if fill < 0.5 else "good"
    return dict(kind=kind, iou=iou, cover=cover, fill=fill)


def corner_tiles(im):
    w, h = im.size
    cw, ch = int(w * SUBTILE_FRAC), int(h * SUBTILE_FRAC)
    return [im.crop((x, y, x + cw, y + ch)) for x in (0, w - cw) for y in (0, h - ch)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("student", help="ckpt@arch")
    ap.add_argument("--part", default="dev")
    ap.add_argument("--out", default="ml/out/region_miss")
    ap.add_argument("--no-subtiles", action="store_true", help="app mode without the 4 corner tiles")
    a = ap.parse_args()
    import torch
    from train_student import DEV, load_net
    ckpt, arch = a.student.split("@", 1) if "@" in a.student else (a.student, "large")
    net = load_net(ckpt, arch=arch).to(DEV).eval()

    def score(ims):
        with torch.no_grad():
            x = torch.stack([to_tensor(letterbox(i)) for i in ims]).to(DEV)
            return net(x).cpu().numpy()[:, NI]

    fillers = sorted(f"ml/data/openimages/img_neg/{f}" for f in os.listdir("ml/data/openimages/img_neg"))
    rows = nude_screen_test(part=a.part)
    os.makedirs(a.out, exist_ok=True)
    res, bad_rebuild = [], 0
    for k, r in enumerate(rows):
        layout, lay, box = rebuild(r["src"], fillers)
        saved = Image.open(r["path"]).convert("RGB")
        if saved.size != lay.size or np.abs(np.asarray(saved, int) - np.asarray(lay, int)).mean() > 6:
            bad_rebuild += 1
            continue
        f = SCREEN_W / saved.width
        scr = saved.resize((SCREEN_W, int(round(saved.height * f))), Image.BICUBIC)
        box = tuple(int(round(v * f)) for v in box)
        regions = pr.find_regions(np.asarray(scr), (0, 0, scr.width, scr.height))
        crops = []
        for x0, y0, x1, y1 in (regions or [(0, 0, scr.width, scr.height)])[:MAX_CLASSIFY]:
            sub = scr.crop((x0, y0, x1, y1))
            crops.append(sub)
            if not a.no_subtiles and max(x1 - x0, y1 - y0) >= SUBTILE_MIN_SIDE:
                crops += corner_tiles(sub)
        p_app = float(score(crops).max())
        p_whole, p_oracle, p_clean = score([scr, scr.crop(box), Image.open(r["src"]).convert("RGB")])
        q = region_quality(regions, box)
        res.append(dict(path=r["path"], group=r["group"], layout=layout, t_nude=r["t_nude"], box=box,
                        regions=regions, n_regions=len(regions), whole=float(p_whole), app=p_app,
                        oracle=float(p_oracle), clean=float(p_clean), **q))
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(rows)}", flush=True)
    tag = "_notiles" if a.no_subtiles else ""
    with open(f"{a.out}/results_{a.part}{tag}.jsonl", "w", encoding="utf-8", newline="\n") as fo:
        for x in res:
            fo.write(json.dumps(x) + "\n")
    report(res, a.part, bad_rebuild)


def report(res, part, bad_rebuild=0):
    pos = [x for x in res if x["t_nude"] == 1]
    neg = [x for x in res if x["t_nude"] == 0]
    print(f"\n== part {part}: {len(pos)} nude / {len(neg)} hard negatives (rebuild mismatches skipped: {bad_rebuild})")
    y = np.array([x["t_nude"] for x in res])
    for m in ("whole", "app", "oracle", "clean"):
        s = np.array([x[m] for x in res])
        au, lo, hi = auc_ci(s, y)
        print(f"  AUC {m:6s} {au:.3f} [{lo:.3f}-{hi:.3f}]")

    print("\n  region quality on the true photo (positives + negatives), by layout:")
    by = defaultdict(Counter)
    for x in res:
        by[x["layout"]][x["kind"]] += 1
    for lay in sorted(by):
        n = sum(by[lay].values())
        iou = np.median([x["iou"] for x in res if x["layout"] == lay])
        nreg = np.median([x["n_regions"] for x in res if x["layout"] == lay])
        print(f"    {lay:8s} n={n:3d}  " + "  ".join(f"{k} {by[lay][k] / n:4.0%}" for k in ("good", "merged", "cut", "none"))
              + f"  | median IoU {iou:.2f}, median regions {nreg:.0f}")

    t = float(np.quantile([x["clean"] for x in pos], 0.02))
    print(f"\n  threshold t = {t:.4f} (98% recall on the clean photos)")
    for m in ("whole", "app", "oracle", "clean"):
        rec = np.mean([x[m] >= t for x in pos])
        fc = {g: f"{np.mean([x[m] >= t for x in neg if x['group'] == g]):.0%}" for g in sorted({x['group'] for x in neg})}
        print(f"    {m:6s} recall {rec:5.1%}  false covers {fc}")
    cause = Counter()
    per_layout = defaultdict(Counter)
    for x in pos:
        if x["app"] >= t:
            c = "caught"
        elif x["clean"] < t:
            c = "model"
        elif x["oracle"] < t:
            c = "size"
        else:
            c = "region"
        cause[c] += 1
        per_layout[x["layout"]][c] += 1
    print(f"  app-mode misses by cause: {dict(cause)}")
    for lay in sorted(per_layout):
        print(f"    {lay:8s} {dict(per_layout[lay])}")
    # negatives: does the region (merged with neighbours / filler photos) change false covers?
    worse = sum(1 for x in neg if x["app"] >= t > x["oracle"])
    better = sum(1 for x in neg if x["oracle"] >= t > x["app"])
    print(f"  negatives covered by app but not by the oracle box: {worse}; the reverse: {better}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--report":
        rs = [json.loads(l) for l in open(sys.argv[2])]
        report(rs, os.path.basename(sys.argv[2]))
    else:
        main()
