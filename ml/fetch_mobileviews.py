"""Phone screens with photos from MobileViews (mllmTeam/MobileViews on Hugging Face, MIT license, 2024 Android apps,
1080 x 2340 screenshots + DroidBot view hierarchies), for the photo-cell map (ml/cellmap.py).

Streams random 500-screen row groups of the parquet files (no full download; ~140 MB each) and keeps screens with
at least one photo. Boxes come from the view hierarchy (like DOM rects for web screens): visible image views,
both sides >= 128 px, not (almost) the whole screen. A box is a photo only if it covers <= half the
screen and has >= 100 colours (8 levels per channel; the web rule region_bench.photographic uses 40, which let logos
and background graphics through here); full-screen backgrounds, icons, logos, drawings and image buttons go to
ignore (neither photo nor not-photo in training). Screens whose
hierarchy is too thin to trust (WebView / Flutter / one big custom view: photos there have no view) are skipped.

    ml/.venv/Scripts/python ml/fetch_mobileviews.py ml/data/mobileviews --groups 24 [--per-app 6] [--seed 0]

Writes <out>/<id>.jpg and <out>/rects.jsonl ({"file", "app", "photos": [[l,t,r,b]], "ignore", "n_views"}). Re-runs skip
row groups already done (<out>/groups_done.txt).
"""
import argparse
import io
import json
import os
import random

import sys

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MIN_COLOURS = 100
MAX_SHARE = 0.5


def colours(img, p):
    a = img[p[1]:p[3]:6, p[0]:p[2]:6].reshape(-1, 3) >> 5
    return len(np.unique(a[:, 0] * 64 + a[:, 1] * 8 + a[:, 2]))

REPO = "datasets/mllmTeam/MobileViews/MobileViews_Screenshots_ViewHierarchies/Parquets/"
FILES = ["MobileViews_0-150000.parquet", "MobileViews_150001-291197.parquet",
         "MobileViews_300000-400000.parquet", "MobileViews_400000-522301.parquet"]
MIN_SIDE = 128
THIN = ("WebView", "FlutterView", "SurfaceView", "TextureView", "UnityPlayer", "GLSurfaceView")


def photo_boxes(vh):
    W, H = vh.get("width", 1080), vh.get("height", 2340)
    if W > H:  # DroidBot writes width/height swapped for portrait screens
        W, H = H, W
    views = vh.get("views") or []
    if len(views) < 15 or any(any(k in (v.get("class") or "") for k in THIN) for v in views):
        return None, len(views)
    out = []
    for v in views:
        c = v.get("class") or ""
        if not v.get("visible") or not ("ImageView" in c or c.endswith(".Image") or "ImageButton" in c):
            continue
        button = "ImageButton" in c
        (l, t), (r, b) = v.get("bounds") or [[0, 0], [0, 0]]
        l, t, r, b = max(l, 0), max(t, 0), min(r, W), min(b, H)
        if r - l < MIN_SIDE or b - t < MIN_SIDE or (r - l) * (b - t) > 0.9 * W * H:
            continue
        box = [l, t, r, b, button]
        if box not in out:
            out.append(box)
    return out, len(views)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--groups", type=int, default=24)
    ap.add_argument("--per-app", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fs = HfFileSystem()
    rnd = random.Random(a.seed)
    files = []
    for name in FILES:
        f = fs.open(REPO + name, "rb", block_size=8 << 20)
        files.append((name, f, pq.ParquetFile(f)))
    picks = [(i, rnd.randrange(pf.metadata.num_row_groups)) for _ in range(a.groups) for i, (_, _, pf) in
             [rnd.choice(list(enumerate(files)))]]
    donef = os.path.join(a.out, "groups_done.txt")
    done = set(open(donef).read().split()) if os.path.exists(donef) else set()
    per_app = {}
    for line in open(os.path.join(a.out, "rects.jsonl"), encoding="utf-8") if os.path.exists(
            os.path.join(a.out, "rects.jsonl")) else []:
        app = json.loads(line)["app"]
        per_app[app] = per_app.get(app, 0) + 1
    kept = 0
    for fi, g in picks:
        name, _, pf = files[fi]
        key = f"{name}:{g}"
        if key in done:
            continue
        t = pf.read_row_group(g)
        ims, js = t.column("image_content"), t.column("json_content")
        rows = []
        for k in range(t.num_rows):
            try:
                vh = json.loads(js[k].as_py())
            except (TypeError, ValueError):
                continue
            app = (vh.get("foreground_activity") or "?").split("/")[0]
            boxes, nv = photo_boxes(vh)
            if not boxes or per_app.get(app, 0) >= a.per_app:
                continue
            im = Image.open(io.BytesIO(ims[k].as_py())).convert("RGB")
            if im.size[0] > im.size[1] or im.size[0] != 1080:
                continue
            px = np.asarray(im)
            area = px.shape[0] * px.shape[1]
            photos = [b[:4] for b in boxes if not b[4] and (b[2] - b[0]) * (b[3] - b[1]) <= MAX_SHARE * area
                      and colours(px, b[:4]) >= MIN_COLOURS]
            ignore = [b[:4] for b in boxes if b[:4] not in photos]
            if not photos:
                continue
            fid = f"mv{fi}_{g:03d}_{k:03d}"
            im.save(os.path.join(a.out, fid + ".jpg"), quality=92)
            rows.append(dict(file=fid + ".jpg", app=app, photos=photos, ignore=ignore, n_views=nv))
            per_app[app] = per_app.get(app, 0) + 1
        with open(os.path.join(a.out, "rects.jsonl"), "a", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        with open(donef, "a") as fh:
            fh.write(key + "\n")
        kept += len(rows)
        print(f"{key}: kept {len(rows)} (total {kept}, apps {len(per_app)})", flush=True)


if __name__ == "__main__":
    main()
