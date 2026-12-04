"""Nudity-in-a-screenshot TEST set: every nude_test image pasted into a phone-like layout.

All our nudity positives are clean Commons photos (one large subject). In the app a region can be a
whole feed post, a grid of thumbnails or an article column where the person is small and surrounded
by UI and text. This builds that situation synthetically, for nudity positives AND the hard
negatives (bikini, lingerie, shirtless men), so recall and false covers can be measured there.
Test only, never in dataset.build(). Viewing adult images to label/debug is allowed since 4 Dec.

    ml/.venv/Scripts/python ml/make_screen_test.py
Writes ml/data/nude_screen_test/img/*.jpg and labels.jsonl (path, src, group, layout, t_nude).

Layouts (chosen by a stable hash of the source path, same for positives and negatives):
  post    : photo with header bar, avatar and Hebrew caption lines (train_student.fake_screen)
  grid3   : 3x3 thumbnail grid, the test photo in one cell, the others no-people photos
  grid2   : 2x2 grid, same idea
  article : photo at 35-55% width next to / under a block of Hebrew text lines
Filler photos come from ml/data/openimages/img_neg (trusted no-people images).
"""
import json
import os
import random
import sys
import zlib

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import nude_test  # noqa: E402
from train_student import FONT, HEB, fake_screen  # noqa: E402

OUT = "ml/data/nude_screen_test"
W, H = 720, 960  # a phone-ish region before the app crops/letterboxes it


def cover(im, w, h):
    s = max(w / im.width, h / im.height)
    im = im.resize((max(w, int(im.width * s)), max(h, int(im.height * s))))
    x, y = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((x, y, x + w, y + h))


def text_lines(d, x0, y0, x1, y1, rng, fg):
    for y in range(y0, y1 - 20, 30):
        n = rng.randrange(10, 45)
        d.text((x0, y), "".join(rng.choice(HEB) for _ in range(n))[: max(5, (x1 - x0) // 12)], fill=fg, font=FONT)


def grid(im, k, fillers, rng):
    cell = W // k
    c = Image.new("RGB", (cell * k, cell * k), (255, 255, 255))
    spot = rng.randrange(k * k)
    for i in range(k * k):
        src = im if i == spot else Image.open(rng.choice(fillers)).convert("RGB")
        c.paste(cover(src, cell - 4, cell - 4), ((i % k) * cell + 2, (i // k) * cell + 2))
    return c


def article(im, rng):
    dark = rng.random() < 0.3
    bg, fg = ((18, 18, 18), (230, 230, 230)) if dark else ((255, 255, 255), (30, 30, 30))
    c = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(c)
    f = rng.uniform(0.35, 0.55)
    pw = int(W * f)
    ph = int(pw * im.height / im.width)
    ph = min(ph, H - 120)
    pw = int(ph * im.width / im.height)
    x = rng.choice([16, W - pw - 16])
    y = rng.randrange(60, max(61, H - ph - 40))
    c.paste(im.resize((pw, ph)), (x, y))
    tx0, tx1 = (x + pw + 16, W - 16) if x == 16 else (16, x - 16)
    text_lines(d, tx0, 40, tx1, H - 20, rng, fg)
    text_lines(d, 16, 10, W - 16, 40, rng, fg)
    return c


def main():
    fillers = sorted(f"ml/data/openimages/img_neg/{f}" for f in os.listdir("ml/data/openimages/img_neg"))
    os.makedirs(f"{OUT}/img", exist_ok=True)
    rows = []
    for r in nude_test():
        h = zlib.crc32(r["path"].encode())
        rng = random.Random(h)
        layout = ("post", "grid3", "grid2", "article")[h % 4]
        im = Image.open(r["path"]).convert("RGB")
        if layout == "post":
            out = fake_screen(im, rng)
        elif layout == "grid3":
            out = grid(im, 3, fillers, rng)
        elif layout == "grid2":
            out = grid(im, 2, fillers, rng)
        else:
            out = article(im, rng)
        out.thumbnail((720, 960))
        p = f"{OUT}/img/{layout}_{os.path.basename(r['path'])}"
        out.save(p, quality=85)
        rows.append(dict(path=p, src=r["path"], group=r["group"], layout=layout, t_nude=r["t_nude"]))
    with open(f"{OUT}/labels.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(rows), Counter((r["layout"], r["t_nude"]) for r in rows))


if __name__ == "__main__":
    main()
