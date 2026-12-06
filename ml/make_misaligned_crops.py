"""Misaligned phone crops for v7 (6 Dec 2026): what the app really classifies when a region does not match
the photo (scroll offset, WhatsApp doodle wallpaper detected as photo): part of a photo + chat wallpaper,
sometimes with dark bars. A modest trip photo scored revealing 0.65 on such a crop (0.27 on the whole photo).

    ml/.venv/Scripts/python ml/make_misaligned_crops.py ml/data/synth_misalign 5000

Writes <out>/img/*.jpg and <out>/labels.jsonl. Sources are dataset.build() training rows only (test sets,
leaks and minor-flagged rows are already out). Labels follow the zoom rule: a crop cannot add skin, so every
known 0 stays 0; a 1 may be cropped out, so it becomes unknown (None) and the teacher's soft label decides for
the student. Wallpaper-only crops (no photo) are all 0.
"""
import json
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import ALL_TARGETS, build  # noqa: E402

W = 720  # phone-width canvas, scaled down from 1080


def doodle_wallpaper(rng, w, h):
    """WhatsApp-like doodle wallpaper: thin low-contrast line icons on a flat dark or light background."""
    dark = rng.random() < 0.7
    bg = (rng.randint(8, 30), rng.randint(12, 32), rng.randint(14, 34)) if dark else \
         (rng.randint(215, 240), rng.randint(210, 235), rng.randint(195, 225))
    fg = tuple(min(255, c + 22) for c in bg) if dark else tuple(max(0, c - 28) for c in bg)
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    for _ in range(int(w * h / 2500)):
        x, y, s = rng.randint(0, w), rng.randint(0, h), rng.randint(10, 34)
        k = rng.randint(0, 5)
        if k == 0:
            d.ellipse((x, y, x + s, y + s), outline=fg, width=2)
        elif k == 1:
            d.rectangle((x, y, x + s, y + int(s * 0.7)), outline=fg, width=2)
        elif k == 2:
            pts = [(x + s / 2 + s / 2 * math.cos(a * math.pi / 2.5), y + s / 2 + s / 2 * math.sin(a * math.pi / 2.5))
                   for a in range(5)]
            d.polygon(pts, outline=fg)
        elif k == 3:
            d.arc((x, y, x + s, y + s), rng.randint(0, 180), rng.randint(180, 360), fill=fg, width=2)
        else:
            d.line([(x + i * s / 6, y + (s / 4) * math.sin(i)) for i in range(7)], fill=fg, width=2)
    return im


def bubble_screen(rng, photo):
    """A chat screen: wallpaper with the photo inside a rounded message bubble at a random height."""
    h = int(W * rng.uniform(1.6, 2.1))
    scr = doodle_wallpaper(rng, W, h)
    pw = int(W * rng.uniform(0.55, 0.85))
    ph = int(pw * photo.height / photo.width)
    ph = min(ph, int(h * 0.6))
    pw = int(ph * photo.width / photo.height)
    x = rng.choice([12, W - pw - 12])
    y = rng.randint(40, h - ph - 40)
    bubble = (24, 60, 45) if rng.random() < 0.5 else (32, 44, 51)
    d = ImageDraw.Draw(scr)
    d.rounded_rectangle((x - 6, y - 6, x + pw + 6, y + ph + 30), radius=18, fill=bubble)
    scr.paste(photo.resize((pw, ph)), (x, y))
    return scr, (x, y, x + pw, y + ph)


def misaligned_window(rng, box, sw, sh):
    """A window the size of the photo box, shifted by 10-45% of its height and/or width."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    dy = int(bh * rng.uniform(0.1, 0.45)) * rng.choice([-1, 1])
    dx = int(bw * rng.uniform(0.0, 0.3)) * rng.choice([-1, 1]) if rng.random() < 0.5 else 0
    wx0 = min(max(0, x0 + dx), sw - bw)
    wy0 = min(max(0, y0 + dy), sh - bh)
    return (wx0, wy0, wx0 + bw, wy0 + bh)


def main():
    out, n = sys.argv[1], int(sys.argv[2])
    os.makedirs(f"{out}/img", exist_ok=True)
    rng = random.Random(21)
    rows = [r for r in build() if r.get("t_woman") == 1 or r.get("t_manpart") == 1 or r.get("t_reveal") is not None]
    rows = [r for r in rows if not r["src"].startswith(("synth", "misalign"))]
    rng.shuffle(rows)
    n_wall = n // 6
    with open(f"{out}/labels.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for k in range(n):
            if k < n_wall:  # wallpaper-only region (the app detects doodles as photos): all 0
                im = doodle_wallpaper(rng, rng.randint(300, 700), rng.randint(250, 700))
                lab = dict.fromkeys(ALL_TARGETS, 0)
                src, mode = "", "wallpaper"
            else:
                r = rows[(k - n_wall) % len(rows)]
                try:
                    photo = Image.open(r["path"]).convert("RGB")
                except Exception:  # noqa: BLE001
                    continue
                scr, box = bubble_screen(rng, photo)
                win = misaligned_window(rng, box, *scr.size)
                im = scr.crop(win)
                if rng.random() < 0.3:  # dark bars, as in some captured tiles
                    a = np.asarray(im).copy()
                    b = int(a.shape[0] * rng.uniform(0.1, 0.35))
                    a[-b:] = 0 if rng.random() < 0.5 else a[-b:]
                    im = Image.fromarray(a)
                if rng.random() < 0.3:
                    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
                lab = {t: (0 if r.get(t) == 0 else None) for t in ALL_TARGETS}
                src, mode = r["path"], "misaligned"
            im.thumbnail((512, 512))
            p = f"{out}/img/{k:05d}_{mode}.jpg"
            im.save(p, quality=88)
            fh.write(json.dumps(dict(path=p, src_path=src, mode=mode, **lab)) + "\n")
    print(n, "crops written,", n_wall, "wallpaper-only")


if __name__ == "__main__":
    main()
