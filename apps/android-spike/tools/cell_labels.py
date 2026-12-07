"""Helpers for labelling photo boxes on phone screens (training/test data for the photo-cell model;
brief: docs/cell-model-labeling.md).

    ml/.venv/Scripts/python apps/android-spike/tools/cell_labels.py prep  <dir>
    ml/.venv/Scripts/python apps/android-spike/tools/cell_labels.py zoom  <dir> <file.png> l t r b
    ml/.venv/Scripts/python apps/android-spike/tools/cell_labels.py check <dir>
    ml/.venv/Scripts/python apps/android-spike/tools/cell_labels.py masks <dir> [<dir> ...] --out <file.npz>
    ml/.venv/Scripts/python apps/android-spike/tools/cell_labels.py bench <dir>

prep   writes <dir>/grid/<name>.jpg: the screen at full resolution with a labelled 100 px grid and the UI-tree
       candidates (candidates.jsonl, if any) dashed in yellow. Read coordinates off the grid.
zoom   writes <dir>/zoom/<name>_<l>_<t>.jpg: a full-resolution crop (+40 px margin) with 10 px ticks and the
       current labels drawn, to place an edge to within a few pixels.
check  validates <dir>/labels.jsonl (bounds, sizes, overlaps, mostly-flat boxes, unanswered candidates,
       screens without a label line) and draws <dir>/review/*.jpg (green photo, blue avatar, grey ignore).
masks  turns boxes into per-cell targets on the PhotoRegions grid (cells of 32x32 screen px): 1 photo,
       2 avatar, 0 not photo, 255 unknown (ignore boxes, and cells only partly inside a box).
bench  writes <dir>/rects.jsonl in the ml/region_bench.py format (photos + avatars) for
       `ml/region_bench.py eval <dir>`.

labels.jsonl, one line per screen:
  {"file": "x.png", "app": "ynet", "theme": "light", "photos": [[l, t, r, b], ...], "avatars": [...],
   "ignore": [...], "notes": "", "labeler": "antigravity-v1"}
Coordinates are full-resolution screen pixels (1080x2460 on the Redmi 13), r and b exclusive.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELL = 32           # PhotoRegions cell = CELL (4) x SAMPLE (8) screen px
MIN_SIDE = 128      # spec 3.3.3.2: smaller photos/avatars go to "ignore"
PARTIAL = (0.25, 0.75)  # a cell with this share inside a box is unknown (255) in the masks


def _font(size):
    for f in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def _jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


def _screens(d):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "*.png")))


def _labels(d):
    return {r["file"]: r for r in _jsonl(os.path.join(d, "labels.jsonl"))}


def _candidates(d):
    return {r["file"]: r["photos"] for r in _jsonl(os.path.join(d, "candidates.jsonl"))}


def _dashed(draw, box, color, width=4, dash=18):
    l, t, r, b = box
    for x in range(l, r, 2 * dash):
        draw.line([(x, t), (min(x + dash, r), t)], fill=color, width=width)
        draw.line([(x, b), (min(x + dash, r), b)], fill=color, width=width)
    for y in range(t, b, 2 * dash):
        draw.line([(l, y), (l, min(y + dash, b))], fill=color, width=width)
        draw.line([(r, y), (r, min(y + dash, b))], fill=color, width=width)


def _draw_labels(draw, lab, width=6):
    for key, color in (("photos", (0, 230, 0)), ("avatars", (40, 120, 255)), ("ignore", (150, 150, 150))):
        for box in lab.get(key, []):
            draw.rectangle(box, outline=color, width=width)


def prep(d):
    os.makedirs(os.path.join(d, "grid"), exist_ok=True)
    cand, f = _candidates(d), _font(26)
    for name in _screens(d):
        im = Image.open(os.path.join(d, name)).convert("RGB")
        dr = ImageDraw.Draw(im)
        w, h = im.size
        for x in range(0, w, 100):
            dr.line([(x, 0), (x, h)], fill=(255, 0, 255) if x % 500 == 0 else (255, 80, 80), width=2)
            dr.text((x + 3, 3), str(x), fill=(255, 255, 0), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
        for y in range(0, h, 100):
            dr.line([(0, y), (w, y)], fill=(255, 0, 255) if y % 500 == 0 else (255, 80, 80), width=2)
            dr.text((3, y + 3), str(y), fill=(255, 255, 0), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
        for box in cand.get(name, []):
            _dashed(dr, box, (255, 220, 0))
        im.save(os.path.join(d, "grid", name.replace(".png", ".jpg")), quality=85)
    print("grids in", os.path.join(d, "grid"))


def zoom(d, name, l, t, r, b):
    os.makedirs(os.path.join(d, "zoom"), exist_ok=True)
    im = Image.open(os.path.join(d, name)).convert("RGB")
    dr = ImageDraw.Draw(im)
    lab = _labels(d).get(name)
    if lab:
        _draw_labels(dr, lab, width=2)
    m = 40
    box = (max(0, l - m), max(0, t - m), min(im.width, r + m), min(im.height, b + m))
    crop = im.crop(box)
    scale = max(1, int(900 / max(crop.size)))
    crop = crop.resize((crop.width * scale, crop.height * scale), Image.NEAREST)
    cd, f = ImageDraw.Draw(crop), _font(14)
    for x in range(box[0] - box[0] % 10, box[2], 10):
        X = (x - box[0]) * scale
        cd.line([(X, 0), (X, 16 if x % 50 else 30)], fill=(255, 0, 255), width=1)
        if x % 50 == 0:
            cd.text((X + 2, 30), str(x), fill=(255, 255, 0), font=f, stroke_width=1, stroke_fill=(0, 0, 0))
    for y in range(box[1] - box[1] % 10, box[3], 10):
        Y = (y - box[1]) * scale
        cd.line([(0, Y), (16 if y % 50 else 30, Y)], fill=(255, 0, 255), width=1)
        if y % 50 == 0:
            cd.text((32, Y + 2), str(y), fill=(255, 255, 0), font=f, stroke_width=1, stroke_fill=(0, 0, 0))
    out = os.path.join(d, "zoom", f"{name[:-4]}_{l}_{t}.jpg")
    crop.save(out, quality=90)
    print(out)


def _flat_share(a, box):
    """Share of 8 px blocks inside box with a luma range <= 8 (flat page, placeholder, padding)."""
    l, t, r, b = box
    x = a[t:b, l:r].astype(np.int16)
    y = (x[..., 0] * 299 + x[..., 1] * 587 + x[..., 2] * 114) // 1000
    h, w = y.shape[0] // 8, y.shape[1] // 8
    if h == 0 or w == 0:
        return 1.0
    blk = y[:h * 8, :w * 8].reshape(h, 8, w, 8)
    rng = blk.max(axis=(1, 3)) - blk.min(axis=(1, 3))
    return float((rng <= 8).mean())


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
    return ix / ua if ua else 0.0


def _inside(c, box):
    ix = max(0, min(c[2], box[2]) - max(c[0], box[0])) * max(0, min(c[3], box[3]) - max(c[1], box[1]))
    return ix / max(1, (c[2] - c[0]) * (c[3] - c[1]))


def check(d):
    labs, cand = _labels(d), _candidates(d)
    os.makedirs(os.path.join(d, "review"), exist_ok=True)
    problems = 0

    def warn(name, msg):
        nonlocal problems
        problems += 1
        print(f"  {name}: {msg}")

    for name in _screens(d):
        if name not in labs:
            warn(name, "no line in labels.jsonl")
    for name, lab in labs.items():
        p = os.path.join(d, name)
        if not os.path.exists(p):
            warn(name, "labels.jsonl names a missing file")
            continue
        im = Image.open(p).convert("RGB")
        a = np.asarray(im)
        h, w = a.shape[:2]
        for k in ("app", "theme", "photos"):
            if k not in lab:
                warn(name, f"missing key {k!r}")
        allb = [(k, b) for k in ("photos", "avatars", "ignore") for b in lab.get(k, [])]
        for k, b in allb:
            if len(b) != 4 or not all(isinstance(v, int) for v in b):
                warn(name, f"{k} box {b} is not 4 ints")
                continue
            l, t, r, bb = b
            if not (0 <= l < r <= w and 0 <= t < bb <= h):
                warn(name, f"{k} box {b} out of the {w}x{h} screen or inverted")
                continue
            if k != "ignore" and min(r - l, bb - t) < MIN_SIDE:
                warn(name, f"{k} box {b} under {MIN_SIDE} px: icons/emoji are not labelled; use ignore if unsure")
            if k == "photos" and _flat_share(a, b) > 0.6:
                warn(name, f"photo box {b} is {_flat_share(a, b):.0%} flat: placeholder, padding or a misplaced box?")
        pos = [b for k, b in allb if k != "ignore" and len(b) == 4]
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                if _iou(pos[i], pos[j]) > 0.3:
                    warn(name, f"boxes {pos[i]} and {pos[j]} overlap (IoU {_iou(pos[i], pos[j]):.2f}): duplicate?")
        for c in cand.get(name, []):
            if not any(_inside(c, b) > 0.5 for _, b in allb) and not lab.get("rejected_candidates_checked"):
                warn(name, f"UI-tree candidate {c} not labelled: if it is an icon/graphic/hidden view, set "
                           f"\"rejected_candidates_checked\": true after checking all of them")
                break
        dr = ImageDraw.Draw(im)
        _draw_labels(dr, lab)
        im.thumbnail((540, 1240))
        im.save(os.path.join(d, "review", name.replace(".png", ".jpg")), quality=80)
    print(f"{len(labs)} labelled screens, {problems} problem(s); review sheets in {os.path.join(d, 'review')}")
    return problems


def cell_mask(lab, w, h):
    gw, gh = w // CELL, h // CELL
    m = np.zeros((gh, gw), np.uint8)
    yy, xx = np.mgrid[0:gh, 0:gw]
    x0, y0 = xx * CELL, yy * CELL
    for key, val in (("photos", 1), ("avatars", 2), ("ignore", 255)):
        for l, t, r, b in lab.get(key, []):
            ix = np.clip(np.minimum(x0 + CELL, r) - np.maximum(x0, l), 0, None)
            iy = np.clip(np.minimum(y0 + CELL, b) - np.maximum(y0, t), 0, None)
            share = ix * iy / (CELL * CELL)
            if val == 255:
                m[share > 0] = 255
            else:
                m[(share >= PARTIAL[1]) & (m != 255)] = val
                m[(share > PARTIAL[0]) & (share < PARTIAL[1])] = 255
    return m


def masks(dirs, out):
    files, ms, apps = [], [], []
    for d in dirs:
        for name, lab in _labels(d).items():
            w, h = Image.open(os.path.join(d, name)).size
            files.append(os.path.join(d, name))
            ms.append(cell_mask(lab, w, h))
            apps.append(lab.get("app", ""))
    np.savez_compressed(out, files=np.array(files), apps=np.array(apps), masks=np.stack(ms))
    print(len(files), "screens ->", out)


def bench(d):
    with open(os.path.join(d, "rects.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for name, lab in _labels(d).items():
            f.write(json.dumps({"url": "app:" + lab.get("app", "unknown"), "file": name,
                                "photos": lab.get("photos", []) + lab.get("avatars", [])}) + "\n")
    print("wrote", os.path.join(d, "rects.jsonl"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "zoom", "check", "masks", "bench"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.args[0])
    elif a.cmd == "zoom":
        zoom(a.args[0], a.args[1], *map(int, a.args[2:6]))
    elif a.cmd == "check":
        raise SystemExit(1 if check(a.args[0]) else 0)
    elif a.cmd == "masks":
        masks(a.args, a.out)
    else:
        bench(a.args[0])


if __name__ == "__main__":
    main()
