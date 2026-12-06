"""Phone-resolution twin of ml/make_screen_test.py: nude_test_hr photos in full 1080x2460 screens (Redmi 13).

Why: nude_screen_test is 720 px wide and built from 512 px photos, so it cannot show whether a 448/512 px
model input helps. Here the photo is pasted from the 1600 px source (downscaled only as the layout needs). Test only.

PRIMARY artifacts = the full screens + the pasted photo's box (PhotoRegions is not final and keeps changing):
    ml/.venv/Scripts/python ml/make_screen_test_hr.py
writes ml/data/nude_screen_test_hr/img/*.jpg + labels.jsonl (path, src, src512, group, layout, t_nude, box)
and ORACLE crops = what a perfect region splitter would hand the model, cut from the full screen:
    oracle/<stem>_tight.jpg   the pasted photo box exactly
    oracle/<stem>_margin.jpg  the box grown by a seeded random 5-15% of its size per side (surrounding UI/text),
                              clipped to the content area
    oracle.jsonl              path, screen, src, group, layout, t_nude, kind (tight/margin), box
Regions from the app's real splitter are a separate, re-runnable step: ml/screen_regions_hr.py (rerun it
whenever photo_regions.py / PhotoRegions.kt changes; it wipes and regenerates regions/).

Layouts: same as make_screen_test.py, chosen by the SAME stable hash of the 512 px source path, so a photo
gets the same layout as in nude_screen_test (the random geometry differs: the canvas is new).
  post    : header + avatar, the photo at full width (minus a small margin), caption lines, then
            no-people filler posts down the screen
  grid3   : 3-column grid (cells ~356 px, like an Instagram profile) under a profile header; the test photo
            in one of the first 9 cells, the rest no-people fillers
  grid2   : 2-column grid (cells ~536 px), test photo in one of the first 4 cells
  article : photo at 35-55% width next to Hebrew text lines, text down the whole screen
Grid cells are centre-cropped to a square (as in make_screen_test.py), so a cell can lose part of the body.
Status bar (104 px) and nav bar (68 px) are drawn; CONTENT is the area between them (the app's search area).
"""
import json
import os
import random
import sys
import zlib
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_student import HEB  # noqa: E402

SRC = "ml/data/nude_test_hr/labels.jsonl"
OUT = "ml/data/nude_screen_test_hr"
W, H = 1080, 2460
TOP, BOT = 104, 68            # Redmi 13 status / nav bars (photo_regions.main uses the same)
CONTENT = (0, TOP, W, H - BOT)
try:
    FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 33)
except OSError:
    FONT = ImageFont.load_default()
FILLERS = sorted(f"ml/data/openimages/img_neg/{f}" for f in os.listdir("ml/data/openimages/img_neg"))


def cover(im, w, h):
    s = max(w / im.width, h / im.height)
    im = im.resize((max(w, round(im.width * s)), max(h, round(im.height * s))), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((x, y, x + w, y + h))


def fit(im, w, h):
    s = min(w / im.width, h / im.height)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)


def filler(rng):
    return Image.open(rng.choice(FILLERS)).convert("RGB")


def text_lines(d, x0, y0, x1, y1, rng, fg, step=45):
    for y in range(y0, y1 - 30, step):
        n = rng.randrange(10, 45)
        d.text((x0, y), "".join(rng.choice(HEB) for _ in range(n))[: max(5, (x1 - x0) // 18)], fill=fg, font=FONT)


def canvas(rng):
    dark = rng.random() < 0.4
    bg, fg = ((18, 18, 18), (230, 230, 230)) if dark else ((250, 250, 250), (30, 30, 30))
    c = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(c)
    d.rectangle((0, 0, W, TOP - 1), fill=(0, 0, 0) if dark else (240, 240, 240))
    d.text((40, 35), "12:34", fill=fg, font=FONT)
    d.rectangle((0, H - BOT, W, H), fill=(0, 0, 0) if dark else (240, 240, 240))
    return c, d, bg, fg


def post(im, rng):
    c, d, bg, fg = canvas(rng)
    side = int(W * rng.uniform(0, 0.05))
    y = TOP + rng.randrange(60, 200)  # app bar
    text_lines(d, 30, TOP + 10, W - 30, y - 10, rng, fg)
    box = None
    first = True
    while y < H - BOT - 200:
        src = im if first else filler(rng)
        hdr = rng.randrange(90, 140)
        r = hdr // 3
        d.ellipse((20, y + hdr // 2 - r, 20 + 2 * r, y + hdr // 2 + r), fill=tuple(rng.randrange(256) for _ in range(3)))
        text_lines(d, 40 + 2 * r, y + hdr // 2 - 20, W - 30, y + hdr // 2 + 40, rng, fg)
        y += hdr
        p = fit(src, W - 2 * side, int(1.5 * (W - 2 * side)))
        x = (W - p.width) // 2
        c.paste(p, (x, y))
        if first:
            box = (x, y, x + p.width, y + p.height)
        y += p.height + 10
        cap = rng.randrange(2, 5) * 45
        text_lines(d, 20, y, W - 20, y + cap + 30, rng, fg)
        y += cap + 40
        first = False
    return c, box


def grid(im, k, rng):
    c, d, bg, fg = canvas(rng)
    cell = W // k
    y0 = TOP + rng.randrange(250, 600)  # profile header: avatar + bio lines
    r = 80
    d.ellipse((40, TOP + 40, 40 + 2 * r, TOP + 40 + 2 * r), fill=tuple(rng.randrange(256) for _ in range(3)))
    text_lines(d, 240, TOP + 50, W - 30, y0 - 20, rng, fg)
    spot = rng.randrange(k * k)
    box = None
    i = 0
    while y0 + (i // k) * cell < H - BOT:
        x, y = (i % k) * cell + 2, y0 + (i // k) * cell + 2
        if i == spot:
            c.paste(cover(im, cell - 4, cell - 4), (x, y))
            box = (x, y, x + cell - 4, y + cell - 4)
        else:
            c.paste(cover(filler(rng), cell - 4, cell - 4), (x, y))
        i += 1
    # the last row may run under the nav bar: redraw it on top (the screen ends there)
    ImageDraw.Draw(c).rectangle((0, H - BOT, W, H), fill=(0, 0, 0) if bg[0] < 128 else (240, 240, 240))
    return c, box


def article(im, rng):
    c, d, bg, fg = canvas(rng)
    f = rng.uniform(0.35, 0.55)
    pw = int(W * f)
    ph = min(int(pw * im.height / im.width), H - TOP - BOT - 180)
    p = fit(im, pw, ph)
    pw, ph = p.size
    x = rng.choice([24, W - pw - 24])
    y = rng.randrange(TOP + 90, max(TOP + 91, H - BOT - ph - 60))
    c.paste(p, (x, y))
    tx0, tx1 = (x + pw + 24, W - 24) if x == 24 else (24, x - 24)
    text_lines(d, tx0, y, tx1, y + ph, rng, fg)
    text_lines(d, 24, TOP + 20, W - 24, y - 15, rng, fg)
    text_lines(d, 24, y + ph + 20, W - 24, H - BOT - 10, rng, fg)
    return c, (x, y, x + pw, y + ph)


def main():
    os.makedirs(f"{OUT}/img", exist_ok=True)
    os.makedirs(f"{OUT}/oracle", exist_ok=True)
    rows, orc = [], []
    src_rows = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    for n, r in enumerate(src_rows):
        h = zlib.crc32(r["src512"].encode())  # same hash input as make_screen_test.py (the 512 px path)
        rng = random.Random(h)
        layout = ("post", "grid3", "grid2", "article")[h % 4]
        im = Image.open(r["path"]).convert("RGB")
        out, box = {"post": lambda: post(im, rng), "grid3": lambda: grid(im, 3, rng),
                    "grid2": lambda: grid(im, 2, rng), "article": lambda: article(im, rng)}[layout]()
        stem = f"{layout}_{os.path.splitext(os.path.basename(r['path']))[0]}"
        p = f"{OUT}/img/{stem}.jpg"
        out.save(p, quality=92)
        rows.append(dict(path=p, src=r["path"], src512=r["src512"], group=r["group"], layout=layout,
                         t_nude=r["t_nude"], box=list(box)))
        mr = random.Random(h + 1)
        bw, bh = box[2] - box[0], box[3] - box[1]
        grown = (max(CONTENT[0], box[0] - round(bw * mr.uniform(0.05, 0.15))),
                 max(CONTENT[1], box[1] - round(bh * mr.uniform(0.05, 0.15))),
                 min(CONTENT[2], box[2] + round(bw * mr.uniform(0.05, 0.15))),
                 min(CONTENT[3], box[3] + round(bh * mr.uniform(0.05, 0.15))))
        for kind, b in (("tight", tuple(box)), ("margin", grown)):
            op = f"{OUT}/oracle/{stem}_{kind}.jpg"
            out.crop(b).save(op, quality=92)
            orc.append(dict(path=op, screen=p, src=r["path"], group=r["group"], layout=layout,
                            t_nude=r["t_nude"], kind=kind, box=list(b)))
        if (n + 1) % 100 == 0:
            print(n + 1, "/", len(src_rows), flush=True)
    for name, rs in (("labels.jsonl", rows), ("oracle.jsonl", orc)):
        with open(f"{OUT}/{name}", "w", encoding="utf-8", newline="\n") as f:
            for x in rs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(len(rows), "screens", Counter((x["layout"], x["t_nude"]) for x in rows))
    side = sorted(max(x["box"][2] - x["box"][0], x["box"][3] - x["box"][1]) for x in rows)
    print("photo box max side p10/50/90:", side[len(side) // 10], side[len(side) // 2], side[len(side) * 9 // 10])


if __name__ == "__main__":
    main()
