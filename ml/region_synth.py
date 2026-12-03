"""Synthetic phone layouts for the photo-region benchmark (ml/region_bench.py), with exact ground truth.

Real pages under-represent the hard cases, so this renders local HTML pages built from public no-people
Open Images photos (ml/data/openimages/img_neg) in controlled layouts: Instagram-like grids with 0-8 CSS px
gutters, masonry, feeds, shop cards, news lists with thumbnails touching text, photos on a photo
background, full-bleed stories, carousels, collages, chat bubbles, light and dark themes, plus "hard"
photos (dark/low-texture, product on white). Same viewport and ground-truth JS as region_bench.py; rows
go to <out>/synth.jsonl with "layout" and "src": "synth".

    ml/.venv/Scripts/python ml/region_synth.py ml/data/region_bench --per-layout 10
"""
import io
import json
import os
import random
import sys

from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from region_bench import JS_RECTS, MIN_SIDE  # noqa: E402

SRC = "ml/data/openimages/img_neg"
WORDS = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore "
         "et dolore magna aliqua שלום עולם חדשות היום תמונה מבצע קנו עכשיו מחיר משלוח חינם").split()


def text(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def make_assets(out, rng, n=160):
    """Copies photos as web assets; some become hard: dark/low contrast, or a product on white."""
    d = os.path.join(out, "synth_assets")
    os.makedirs(d, exist_ok=True)
    files = sorted(os.listdir(SRC))
    rng.shuffle(files)
    names = []
    for i, f in enumerate(files[:n]):
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        kind = i % 8
        if kind == 6:      # dark, low texture (night shot, dim interior)
            im = ImageEnhance.Brightness(ImageEnhance.Contrast(im).enhance(0.5)).enhance(0.35)
        elif kind == 7:    # product on white: photo shrunk onto a white canvas
            c = Image.new("RGB", im.size, (255, 255, 255))
            s = im.resize((im.width * 3 // 5, im.height * 3 // 5))
            c.paste(s, ((im.width - s.width) // 2, (im.height - s.height) // 2))
            im = c
        name = f"a{i:03d}_{kind}.jpg"
        im.save(os.path.join(d, name), quality=90)
        names.append(name)
    # blurred background for "photo_bg"
    Image.open(os.path.join(SRC, files[n])).convert("RGB").resize((412, 915)).filter(
        ImageFilter.GaussianBlur(12)).save(os.path.join(d, "bg.jpg"), quality=85)
    return names


def page(rng, imgs, layout):
    pick = lambda: "synth_assets/" + rng.choice(imgs)  # noqa: E731
    dark = layout.endswith("_dark")
    base = layout.removesuffix("_dark")
    bg, fg = ("#000", "#eee") if dark else (rng.choice(["#fff", "#fafafa", "#f0f2f5"]), "#111")
    css = (f"body{{margin:0;background:{bg};color:{fg};font:15px/1.35 sans-serif}}"
           "img{display:block;object-fit:cover} .t{padding:6px 10px}")
    h = []
    if base.startswith("grid"):                       # Instagram profile / explore grid
        gap = int(base[4:])
        h.append(f"<div class=t><b>{text(rng, 2)}</b><br>{text(rng, 12)}</div>")
        h.append(f"<div style='display:grid;grid-template-columns:repeat(3,1fr);gap:{gap}px'>")
        for i in range(24):
            ar = "1/1" if rng.random() < 0.7 else "4/5"
            span = "grid-row:span 2;" if base == "grid1" and i % 10 == 2 else ""
            h.append(f"<img src={pick()} style='width:100%;aspect-ratio:{ar};height:100%;{span}'>")
        h.append("</div>")
    elif base == "masonry":
        gap = rng.choice([2, 4, 8])
        h.append(f"<div style='columns:2;column-gap:{gap}px;padding:{gap}px'>")
        for _ in range(16):
            ar = rng.choice(["2/3", "3/4", "1/1", "4/3", "9/16"])
            h.append(f"<img src={pick()} style='width:100%;aspect-ratio:{ar};margin-bottom:{gap}px'>")
        h.append("</div>")
    elif base == "feed":                              # Instagram/Facebook feed posts
        for _ in range(4):
            h.append(f"<div class=t style='display:flex;align-items:center;gap:8px'>"
                     f"<img src={pick()} style='width:32px;height:32px;border-radius:50%'><b>{text(rng, 2)}</b></div>")
            if rng.random() < 0.3:                    # multi-photo post: two photos side by side, 2px gap
                h.append(f"<div style='display:flex;gap:2px'><img src={pick()} style='width:50%;aspect-ratio:4/5'>"
                         f"<img src={pick()} style='width:50%;aspect-ratio:4/5'></div>")
            else:
                h.append(f"<img src={pick()} style='width:100%;aspect-ratio:{rng.choice(['1/1', '4/5', '16/9'])}'>")
            h.append(f"<div class=t>♡ 💬 ✈<br><b>{text(rng, 1)}</b> {text(rng, 18)}</div>")
    elif base == "shop":                              # product listing cards
        gap = rng.choice([1, 4, 8, 12])
        h.append(f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:{gap}px'>")
        for _ in range(10):
            h.append(f"<div><img src={pick()} style='width:100%;aspect-ratio:3/4'>"
                     f"<div class=t style='padding:4px'>{text(rng, 4)}<br><b>₪{rng.randint(20, 400)}</b></div></div>")
        h.append("</div>")
    elif base == "news":                              # thumbnail touching headline, list rows
        for _ in range(9):
            side = rng.choice(["row", "row-reverse"])
            gap = rng.choice([0, 0, 6, 12])
            h.append(f"<div style='display:flex;flex-direction:{side};gap:{gap}px;border-bottom:1px solid #ccc;"
                     f"padding:{rng.choice([0, 8])}px 0'><img src={pick()} style='width:150px;height:110px'>"
                     f"<div style='flex:1'><b>{text(rng, 9)}</b></div></div>")
    elif base == "touch":                             # photo glued to a colored caption band / another photo
        for _ in range(4):
            band = rng.choice(["#c00", "#036", "#ffd400", "#222"])
            h.append(f"<img src={pick()} style='width:100%;aspect-ratio:16/10'>"
                     f"<div style='background:{band};color:#fff;padding:8px'><b>{text(rng, 8)}</b></div>")
            if rng.random() < 0.5:
                h.append(f"<img src={pick()} style='width:100%;aspect-ratio:2/1'>")
    elif base == "photo_bg":                          # cards over a blurred photo background
        css += "body{background:url(synth_assets/bg.jpg) fixed;background-size:cover}"
        for _ in range(5):
            h.append(f"<div style='margin:10px;display:flex;gap:6px'><img src={pick()} style='width:58%;aspect-ratio:1'>"
                     f"<img src={pick()} style='width:40%;aspect-ratio:3/4'></div>")
    elif base == "story":                             # full-bleed story with overlays
        h.append(f"<div style='position:relative;height:915px'><img src={pick()} style='width:100%;height:100%'>"
                 "<div style='position:absolute;top:8px;left:8px;right:8px;height:3px;background:#fffa'></div>"
                 f"<div style='position:absolute;bottom:80px;left:20px;color:#fff;font-size:22px;"
                 f"text-shadow:0 0 4px #000'>{text(rng, 6)}</div></div>")
    elif base == "carousel":                          # one photo + the next peeking
        for _ in range(3):
            gap = rng.choice([2, 4, 8])
            h.append(f"<div style='display:flex;gap:{gap}px;overflow:hidden;padding:10px 0'>"
                     f"<img src={pick()} style='flex:0 0 80%;aspect-ratio:1'><img src={pick()} style='flex:0 0 80%;aspect-ratio:1'></div>"
                     f"<div class=t>{text(rng, 10)}</div>")
    elif base == "collage":                           # one big + small tiles, 1-3 px gutters
        gap = rng.choice([1, 2, 3])
        for _ in range(2):
            h.append(f"<div style='display:grid;grid-template-columns:2fr 1fr;grid-template-rows:1fr 1fr;"
                     f"gap:{gap}px;height:400px'><img src={pick()} style='grid-row:span 2;width:100%;height:100%'>"
                     f"<img src={pick()} style='width:100%;height:100%'><img src={pick()} style='width:100%;height:100%'></div>"
                     f"<div class=t>{text(rng, 14)}</div>")
    elif base == "chat":                              # chat bubbles with photos
        for i in range(5):
            al = "flex-end" if i % 2 else "flex-start"
            h.append(f"<div style='display:flex;justify-content:{al};padding:6px'><div style='background:"
                     f"{'#d9fdd3' if not dark else '#005c4b'};padding:4px;border-radius:8px;max-width:70%'>"
                     f"<img src={pick()} style='width:240px;height:{rng.choice([180, 240, 300])}px;border-radius:6px'>"
                     f"<div style='padding:2px'>{text(rng, 5)}</div></div></div>")
    return ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<style>{css}</style>") + "".join(h)


LAYOUTS = ["grid0", "grid1", "grid2", "grid4", "grid8", "masonry", "feed", "shop", "news", "touch", "photo_bg",
           "story", "carousel", "collage", "chat", "grid1_dark", "feed_dark", "news_dark", "chat_dark"]


def main(out, per_layout):
    from playwright.sync_api import sync_playwright
    rng = random.Random(7)
    imgs = make_assets(out, rng)
    meta = open(os.path.join(out, "synth.jsonl"), "w", encoding="utf-8", newline="\n")
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": 412, "height": 915}, device_scale_factor=2.625, is_mobile=True,
                            has_touch=True)
        page_ = ctx.new_page()
        for layout in LAYOUTS:
            for k in range(per_layout):
                html = os.path.join(out, f"s_{layout}_{k}.html")
                open(html, "w", encoding="utf-8").write(page(rng, imgs, layout))
                page_.goto("file:///" + os.path.abspath(html).replace("\\", "/"))
                page_.wait_for_load_state("load")
                page_.mouse.wheel(0, rng.choice([0, 0, 150, 400]))
                page_.wait_for_timeout(300)
                shot = Image.open(io.BytesIO(page_.screenshot())).convert("RGB")
                rects = page_.evaluate(JS_RECTS)
                sc = shot.width / 412
                gt = []
                for x0, y0, x1, y1 in rects:
                    r = [round(x0 * sc), round(y0 * sc), round(x1 * sc), round(y1 * sc)]
                    r = [max(0, r[0]), max(0, r[1]), min(shot.width, r[2]), min(shot.height, r[3])]
                    if r[2] - r[0] >= MIN_SIDE and r[3] - r[1] >= MIN_SIDE and r not in gt:
                        gt.append(r)
                name = f"s_{layout}_{k}.webp"
                shot.save(os.path.join(out, name), lossless=True, quality=50, method=4)
                os.remove(html)
                meta.write(json.dumps({"url": "synth:" + layout, "layout": layout, "src": "synth",
                                       "file": name, "photos": gt}) + "\n")
            print(layout, "ok", flush=True)
        b.close()


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[a.index("--per-layout") + 1]) if "--per-layout" in a else 10)
