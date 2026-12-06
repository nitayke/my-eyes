"""Synthetic all-zero negatives for what phone screens show between photos (5 Dec 2026): flat colours,
gradients, loading placeholders, blurred or darkened no-person photos, noise, chat bubbles, link-preview
cards, document pages. v3 scores a plain white image 0.78 woman / 0.85 revealing and a dark gradient
0.76 revealing (a WhatsApp link card's loading placeholder was covered with ~0.5 on every output):
the training set had no such negatives.

    ml/.venv/Scripts/python ml/make_flat_negatives.py ml/data/synth_neg 3000
    ml/.venv/Scripts/python ml/make_flat_negatives.py ml/data/synth_neg_test 400 99   (test only, not in build())
Writes <out>/img/*.jpg and <out>/labels.jsonl (every target 0). No person can appear: the only photos
used are Open Images no-people negatives (labels_nopeople.jsonl), blurred, darkened or shrunk.
"""
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import ALL_TARGETS, _jsonl  # noqa: E402

WORDS = ("hello", "ok", "see you", "thanks!", "meeting at 5", "link", "photo", "lol", "great", "where are you",
         "שלום", "תודה", "מה נשמע", "נתראה", "אני בדרך", "שבת שלום", "קישור", "מצוין", "בסדר", "עוד מעט")


def font(size):
    for f in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/tahoma.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def rand_color(rng, dark=None):
    if dark is None:
        dark = rng.random() < 0.5
    base = rng.randint(0, 70) if dark else rng.randint(170, 255)
    return tuple(int(np.clip(base + rng.randint(-25, 25), 0, 255)) for _ in range(3))


def size(rng):
    w = rng.randint(200, 720)
    return w, int(w * rng.choice([0.4, 0.56, 0.75, 1.0, 1.33, 1.78]))


def flat(rng, nopeople):
    return Image.new("RGB", size(rng), rand_color(rng))


def gradient(rng, nopeople):
    w, h = size(rng)
    a, b = np.array(rand_color(rng)), np.array(rand_color(rng))
    t = np.linspace(0, 1, w if rng.random() < 0.5 else h)
    g = (a[None] * (1 - t[:, None]) + b[None] * t[:, None]).astype(np.uint8)
    arr = np.repeat(g[None], h, 0) if len(t) == w else np.repeat(g[:, None], w, 1)
    return Image.fromarray(arr)


def placeholder(rng, nopeople):  # grey box with an image/play icon, as apps show while loading
    im = gradient(rng, nopeople) if rng.random() < 0.5 else flat(rng, nopeople)
    d = ImageDraw.Draw(im)
    w, h = im.size
    r = min(w, h) // 8
    c = tuple(min(255, v + 40) for v in im.getpixel((w // 2, h // 2)))
    if rng.random() < 0.5:
        d.ellipse((w // 2 - r, h // 2 - r, w // 2 + r, h // 2 + r), fill=c)
        d.polygon([(w // 2 - r // 3, h // 2 - r // 2), (w // 2 - r // 3, h // 2 + r // 2), (w // 2 + r // 2, h // 2)],
                  fill=im.getpixel((0, 0)))
    else:
        d.rectangle((w // 2 - r, h // 2 - r, w // 2 + r, h // 2 + r), outline=c, width=3)
    return im


def noise(rng, nopeople):
    w, h = size(rng)
    arr = np.clip(np.random.default_rng(rng.randint(0, 1 << 30)).normal(rng.randint(30, 220), rng.randint(5, 40),
                                                                        (h, w, 3)), 0, 255).astype(np.uint8)
    return Image.fromarray(arr).filter(ImageFilter.GaussianBlur(rng.uniform(0, 3)))


def blurred_photo(rng, nopeople):
    im = Image.open(rng.choice(nopeople)).convert("RGB")
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(4, 25)))
    if rng.random() < 0.5:  # darkened, as under a dark-mode scrim
        im = Image.fromarray((np.asarray(im) * rng.uniform(0.15, 0.5)).astype(np.uint8))
    return im


def chat(rng, nopeople):
    w, h = size(rng)
    bg = rand_color(rng, dark=rng.random() < 0.6)
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    y = rng.randint(5, 30)
    while y < h - 30:
        bw = rng.randint(w // 4, int(w * 0.8))
        bh = rng.randint(30, 80)
        x = rng.choice([8, w - bw - 8])
        d.rounded_rectangle((x, y, x + bw, y + bh), radius=14, fill=rand_color(rng))
        d.text((x + 12, y + 8), rng.choice(WORDS), fill=rand_color(rng), font=font(rng.randint(16, 30)))
        y += bh + rng.randint(8, 30)
    return im


def link_card(rng, nopeople):  # a link preview: text block + a no-person thumbnail
    w, h = size(rng)
    im = Image.new("RGB", (w, h), rand_color(rng))
    d = ImageDraw.Draw(im)
    tw = int(w * rng.uniform(0.25, 0.45))
    th = int(h * rng.uniform(0.5, 0.9))
    thumb = Image.open(rng.choice(nopeople)).convert("RGB").resize((tw, th))
    im.paste(thumb, (w - tw - 10, 10))
    for k in range(rng.randint(2, 5)):
        d.text((12, 12 + k * 34), rng.choice(WORDS), fill=rand_color(rng), font=font(rng.randint(18, 30)))
    return im


def document(rng, nopeople):
    w, h = size(rng)
    im = Image.new("RGB", (w, h), rand_color(rng, dark=False))
    d = ImageDraw.Draw(im)
    y = 15
    while y < h - 15:
        d.rectangle((15, y, rng.randint(w // 3, w - 15), y + rng.randint(4, 9)), fill=rand_color(rng, dark=True))
        y += rng.randint(14, 28)
    return im


KINDS = (flat, gradient, placeholder, noise, blurred_photo, chat, link_card, document)


def main():
    out, n = sys.argv[1], int(sys.argv[2])
    os.makedirs(f"{out}/img", exist_ok=True)
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 11)  # other seed = held-out test set
    nopeople = [f"ml/data/openimages/img_neg/{r['id']}.jpg" for r in _jsonl("ml/data/openimages/labels_nopeople.jsonl")]
    nopeople = [p for p in nopeople if os.path.exists(p)]
    with open(f"{out}/labels.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for k in range(n):
            kind = KINDS[k % len(KINDS)]
            im = kind(rng, nopeople)
            if max(im.size) > 512:
                im.thumbnail((512, 512))
            p = f"{out}/img/{k:05d}_{kind.__name__}.jpg"
            im.save(p, quality=88)
            fh.write(json.dumps(dict(path=p, kind=kind.__name__, **dict.fromkeys(ALL_TARGETS, 0))) + "\n")
    print(n, "negatives,", len(nopeople), "no-people photos available")


if __name__ == "__main__":
    main()
