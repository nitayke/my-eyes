"""Coverage audit for the photo-cell map: how many labeled photos of each KIND are in train / dev / test.

The labels are boxes, so the kinds are measured from the pixels, automatically (no labeling):
  size      min side of the visible box: tiny < 200 px, small 200-400, big >= 400
  shape     rect / rounded / circle / frameless, from how much of the box's corners and edge midpoints look like
            the background just outside the box (circle: corners do, midpoints don't; frameless cut-out
            sticker: corners and most of the edge do)
  dark      mean luma < 60          white_bg  >= 40% of the box's inner border ring is flat near-white
  cut       touches the screen edge or the system bars
  overlap   intersects another labeled photo / avatar box
  avatar    labeled as avatar (round face icons)

    ml/.venv/Scripts/python ml/cellmap_types.py [--out ml/out/cellmap_types.json]

Synthetic screens record their own kinds (ml/cellmap_synth.py), so they are not audited here.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import cellmap  # noqa: E402

KEYS = ["tiny", "small", "big", "rect", "rounded", "circle", "frameless", "dark", "white_bg", "cut", "overlap",
        "avatar"]


def _ring_outside(a, l, t, r, b, k):
    """Pixels in a k px ring just outside the box (clipped to the screen)."""
    H, W = a.shape[:2]
    parts = []
    if t - k >= 0:
        parts.append(a[t - k:t, l:r].reshape(-1, 3))
    if b + k <= H:
        parts.append(a[b:b + k, l:r].reshape(-1, 3))
    if l - k >= 0:
        parts.append(a[t:b, l - k:l].reshape(-1, 3))
    if r + k <= W:
        parts.append(a[t:b, r:r + k].reshape(-1, 3))
    return np.concatenate(parts) if parts else None


def _like_bg(patch, bg):
    """Share of patch pixels within 18 of the background colour (max abs per channel)."""
    if patch.size == 0:
        return 0.0
    return float((np.abs(patch.reshape(-1, 3).astype(np.int16) - bg).max(1) <= 18).mean())


def shape_of(a, l, t, r, b):
    w, h = r - l, b - t
    k = max(2, min(w, h) // 40)
    ring = _ring_outside(a, l, t, r, b, k)
    if ring is None or len(ring) < 20:
        return "rect"
    vals, counts = np.unique(ring // 8, axis=0, return_counts=True)
    if counts.max() < 0.5 * len(ring):  # busy surroundings (photo next to photo): can't tell, call it rect
        return "rect"
    bg = (vals[counts.argmax()].astype(np.int16) * 8 + 4)
    c = max(3, int(min(w, h) * 0.07))
    corners = [a[t:t + c, l:l + c], a[t:t + c, r - c:r], a[b - c:b, l:l + c], a[b - c:b, r - c:r]]
    corner = [_like_bg(p, bg) for p in corners]
    mx, my = (l + r) // 2, (t + b) // 2
    mids = [a[t:t + c, mx - c // 2:mx + c // 2], a[b - c:b, mx - c // 2:mx + c // 2],
            a[my - c // 2:my + c // 2, l:l + c], a[my - c // 2:my + c // 2, r - c:r]]
    mid = [_like_bg(p, bg) for p in mids]
    n_corner = sum(v > 0.5 for v in corner)
    n_mid = sum(v > 0.5 for v in mid)
    if n_corner >= 3 and n_mid >= 2:
        return "frameless"
    if n_corner >= 3:
        # circle: the corner patch (7% of the side) is fully outside; rounded corners only partly
        return "circle" if np.mean(corner) > 0.85 else "rounded"
    if sum(v > 0.2 for v in corner) >= 3:
        return "rounded"
    return "rect"


def tags_of(a, box, others, avatar, H, W):
    l, t, r, b = [int(round(v)) for v in box]
    l, t, r, b = max(l, 0), max(t, 0), min(r, W), min(b, H)
    if r - l < 8 or b - t < 8:
        return None
    s = min(r - l, b - t)
    out = {"tiny" if s < 200 else "small" if s < 400 else "big"}
    out.add(shape_of(a, l, t, r, b))
    p = a[t:b, l:r].astype(np.float32)
    lum = 0.299 * p[..., 0] + 0.587 * p[..., 1] + 0.114 * p[..., 2]
    if lum.mean() < 60:
        out.add("dark")
    k = max(2, s // 25)
    ring = np.concatenate([lum[:k].ravel(), lum[-k:].ravel(), lum[:, :k].ravel(), lum[:, -k:].ravel()])
    if (ring > 235).mean() >= 0.4:
        out.add("white_bg")
    top, bot = cellmap.PHONE_BARS
    if l <= 2 or r >= W - 2 or t <= top + 2 or b >= H - bot - 2:
        out.add("cut")
    for o in others:
        if o is not box and min(r, o[2]) - max(l, o[0]) > 4 and min(b, o[3]) - max(t, o[1]) > 4:
            out.add("overlap")
            break
    if avatar:
        out.add("avatar")
    return out


def audit_real(part):
    cnt = collections.Counter()
    per_group = collections.defaultdict(collections.Counter)
    n_screens = 0
    for row in cellmap.list_rows(part):
        path, photos, avatars = row[0], row[1], row[2]
        if not photos and not avatars:
            n_screens += 1
            continue
        a = np.asarray(Image.open(path).convert("RGB"))
        H, W = a.shape[:2]
        if row[4] == "web":
            g = np.asarray(Image.fromarray(a).convert("L"), dtype=np.int16)
            photos = [b for b in photos if not cellmap._empty_box(g, b)]
        boxes = list(photos) + list(avatars)
        for i, box in enumerate(boxes):
            tg = tags_of(a, box, boxes, i >= len(photos), H, W)
            if tg is None:
                continue
            cnt["photos"] += 1
            cnt.update(tg)
            grp = "web" if row[4] == "web" else "app"
            per_group[grp]["photos"] += 1
            per_group[grp].update(tg)
        n_screens += 1
    cnt["screens"] = n_screens
    return cnt, per_group


def table(cols):
    names = list(cols)
    print("| kind | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))
    for k in ["screens", "photos"] + KEYS:
        print(f"| {k} | " + " | ".join(str(cols[n].get(k, 0)) for n in names) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ml/out/cellmap_types.json")
    a = ap.parse_args()
    cols, res = {}, {}
    for part in ("train", "dev", "test"):
        c, g = audit_real(part)
        for grp in ("app", "web"):
            cols[f"{part} {grp}"] = dict(g[grp])
        res[part] = {"all": dict(c), **{k: dict(v) for k, v in g.items()}}
        print(part, "done", c["screens"], "screens", flush=True)
    table(cols)
    with open(a.out, "w", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
