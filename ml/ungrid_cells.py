"""Rebuild cell-map screens from the grid renders that survived the 10 Dec 2026 tools/build wipe.

The clean screens (app_bench/cells*/<app>/*.png) were lost; only <app>/grid/*.jpg survived (from Antigravity's
history): the screen with a labelled 100 px grid (apps/android-spike/tools/cell_labels.py prep), JPEG, often
downscaled to 2000 px high. This scales each one back to 1080 px wide, inpaints the grid lines and the number
boxes (OpenCV Telea) and writes <app>/<file>.png under the name labels.jsonl uses. Experiment: the result is an
approximation (blurrier than a real screen), see RECOVERY.md.

    ml/.venv/Scripts/python ml/ungrid_cells.py [--force] [--sample N]
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
from PIL import Image

BENCH = "apps/android-spike/tools/build/app_bench"
W = 1080


def grid_mask(w, h):
    m = np.zeros((h, w), np.uint8)
    for x in range(0, w, 100):
        m[:, max(x - 5, 0):x + 6] = 1
        m[0:38, x:x + 14 + 16 * len(str(x))] = 1          # number box at the top
    for y in range(0, h, 100):
        m[max(y - 5, 0):y + 6, :] = 1
        m[y:y + 38, 0:14 + 16 * len(str(y))] = 1          # number box on the left
    return m


def dash_mask(a):
    """The yellow dashed UI-tree candidate boxes (cell_labels.py _dashed, (255, 220, 0), 4 px): straight yellow
    runs >= 12 px. Plain yellow UI blobs are not straight thin runs, so they mostly stay."""
    a = a.astype(np.int16)
    y = ((a[..., 0] > 190) & (a[..., 1] > 160) & (a[..., 2] < 90)).astype(np.uint8)
    h = cv2.morphologyEx(y, cv2.MORPH_OPEN, np.ones((1, 12), np.uint8))
    v = cv2.morphologyEx(y, cv2.MORPH_OPEN, np.ones((12, 1), np.uint8))
    return cv2.dilate(h | v, np.ones((5, 5), np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--denoise", type=float, default=0, help="fastNlMeans strength against JPEG noise (0 = off)")
    ap.add_argument("--sharpen", type=float, default=0, help="unsharp-mask amount after the upscale (0 = off)")
    ap.add_argument("--only", default="", help="glob part, e.g. cells_test")
    ap.add_argument("--sample", type=int, default=0, help="only the first N screens, for a look")
    a = ap.parse_args()
    done = 0
    for lab in sorted(glob.glob(f"{BENCH}/{a.only or 'cells*'}/*/labels.jsonl")):
        d = os.path.dirname(lab)
        for l in open(lab, encoding="utf-8"):
            if not l.strip():
                continue
            name = json.loads(l)["file"]
            out = f"{d}/{name}"
            g = f"{d}/grid/{os.path.splitext(name)[0]}.jpg"
            if (os.path.exists(out) and not a.force) or not os.path.exists(g):
                continue
            im = Image.open(g).convert("RGB")
            w, h = im.size
            H = round(h * W / w)
            small = np.asarray(im)
            if a.denoise:
                small = cv2.fastNlMeansDenoisingColored(small, None, a.denoise, a.denoise, 5, 15)
            big = np.asarray(Image.fromarray(small).resize((W, H), Image.LANCZOS)) if w != W else small
            dm = cv2.resize(dash_mask(np.asarray(im)), (W, H), interpolation=cv2.INTER_NEAREST)
            mask = grid_mask(W, H) | dm
            clean = cv2.inpaint(np.ascontiguousarray(big[:, :, ::-1]), mask, 4, cv2.INPAINT_TELEA)[:, :, ::-1]
            if a.sharpen:
                bl = cv2.GaussianBlur(clean, (0, 0), 1.5)
                clean = cv2.addWeighted(clean, 1 + a.sharpen, bl, -a.sharpen, 0)
            Image.fromarray(clean).save(out)
            done += 1
            if a.sample and done >= a.sample:
                print("wrote", done)
                return
    print("wrote", done)


if __name__ == "__main__":
    main()
