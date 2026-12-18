"""Generate realistic WhatsApp / Android UI icon, emoji, sticker, and avatar hard-negative crops
from Apache-2.0 Google Noto Emoji PNGs (`ml/out/noto_emoji_repo/2D/png/128`).

Every generated crop has ZERO real people and is labeled trusted 0 on all 6 base targets + 9 zones.
    ml/.venv/Scripts/python -I ml/synth_icons.py --n 1500
"""
import argparse
import glob
import json
import os
import random

from PIL import Image, ImageDraw, ImageFont

EMOJI_DIR = "ml/out/noto_emoji_repo/2D/png/128"
OUT = "ml/data/synth_icons"
HEB = "אבגדהוזחטיכלמנסעפצקרשת "
try:
    FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
    FONT_SM = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
except OSError:
    FONT = FONT_SM = ImageFont.load_default()

ZERO_ROW = {
    "t_woman": 0, "t_casual": 0, "t_reveal": 0, "t_manpart": 0, "t_nude": 0, "t_strong": 0,
    "z_swim": 0, "z_breast": 0, "z_belly": 0, "z_back": 0, "z_shoulder": 0,
    "z_thigh_up": 0, "z_chest": 0, "z_upper_arm": 0, "z_knee": 0,
    "trusted": True,
}


def rand_bg(rng):
    # WhatsApp dark/light wallpapers, app backgrounds, or pastel icon tiles
    palette = [
        (11, 20, 26), (17, 27, 33), (24, 34, 41), (32, 44, 51),  # WA dark
        (239, 234, 226), (245, 240, 232), (255, 255, 255), (240, 242, 245),  # WA light
        (0, 92, 75), (217, 253, 211),  # WA sent bubble green
    ]
    if rng.random() < 0.75:
        base = rng.choice(palette)
        return tuple(max(0, min(255, c + rng.randint(-8, 8))) for c in base)
    return (rng.randrange(256), rng.randrange(256), rng.randrange(256))


def paste_rgba(canvas, im, xy):
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    canvas.paste(im, xy, im)


def make_sample(icons, rng):
    mode = rng.choices(
        ["single_sticker", "chat_bubble", "avatar_row", "emoji_grid", "app_icon"],
        weights=[0.28, 0.24, 0.20, 0.16, 0.12],
    )[0]
    bg = rand_bg(rng)
    fg = (235, 235, 235) if sum(bg) < 380 else (30, 30, 30)

    if mode == "single_sticker":
        # Single emoji/sticker (like a WhatsApp sticker or large reaction)
        sz = rng.randrange(140, 280)
        pad = rng.randrange(12, 48)
        c = Image.new("RGB", (sz + 2 * pad, sz + 2 * pad), bg)
        ic = Image.open(rng.choice(icons)).convert("RGBA").resize((sz, sz), Image.LANCZOS)
        paste_rgba(c, ic, (pad, pad))
        return c

    if mode == "chat_bubble":
        # WhatsApp chat bubble with 1-3 stickers/emojis + optional Hebrew text + timestamp
        w, h = rng.randrange(220, 360), rng.randrange(140, 260)
        c = Image.new("RGB", (w, h), bg)
        d = ImageDraw.Draw(c)
        bub = (0, 92, 75) if sum(bg) < 380 else (217, 253, 211)
        if rng.random() < 0.5:
            bub = (32, 44, 51) if sum(bg) < 380 else (255, 255, 255)
        d.rounded_rectangle((12, 12, w - 12, h - 12), radius=16, fill=bub)
        k = rng.choice([1, 1, 2, 3])
        isz = rng.randrange(56, min(110, (w - 48) // k))
        x0 = 24
        for _ in range(k):
            ic = Image.open(rng.choice(icons)).convert("RGBA").resize((isz, isz), Image.LANCZOS)
            paste_rgba(c, ic, (x0, 24))
            x0 += isz + 10
        txt = "".join(rng.choice(HEB) for _ in range(rng.randrange(6, 22)))
        tfg = (235, 235, 235) if sum(bub) < 380 else (30, 30, 30)
        d.text((24, 24 + isz + 10), txt, fill=tfg, font=FONT)
        d.text((w - 64, h - 30), f"{rng.randrange(24):02d}:{rng.randrange(60):02d}", fill=tfg, font=FONT_SM)
        return c

    if mode == "avatar_row":
        # WhatsApp / Telegram chat list row: circular colored avatar with icon + Hebrew title
        w, h = rng.randrange(260, 380), rng.randrange(84, 130)
        c = Image.new("RGB", (w, h), bg)
        d = ImageDraw.Draw(c)
        r = (h - 20) // 2
        cx, cy = w - 16 - r if rng.random() < 0.7 else 16 + r, h // 2
        ac = (rng.randrange(40, 220), rng.randrange(40, 220), rng.randrange(40, 220))
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ac)
        isz = int(r * 1.45)
        ic = Image.open(rng.choice(icons)).convert("RGBA").resize((isz, isz), Image.LANCZOS)
        paste_rgba(c, ic, (cx - isz // 2, cy - isz // 2))
        tx = 16 if cx > w // 2 else cx + r + 14
        d.text((tx, 18), "".join(rng.choice(HEB) for _ in range(rng.randrange(6, 16))), fill=fg, font=FONT)
        d.text((tx, 48), "".join(rng.choice(HEB) for _ in range(rng.randrange(8, 20))), fill=fg, font=FONT_SM)
        return c

    if mode == "emoji_grid":
        # 2x2 or 3x3 emoji/sticker picker grid
        g = rng.choice([2, 3])
        cell = rng.randrange(64, 100)
        pad = 12
        sz = g * cell + (g + 1) * pad
        c = Image.new("RGB", (sz, sz), bg)
        for r in range(g):
            for col in range(g):
                ic = Image.open(rng.choice(icons)).convert("RGBA").resize((cell, cell), Image.LANCZOS)
                paste_rgba(c, ic, (pad + col * (cell + pad), pad + r * (cell + pad)))
        return c

    # app_icon: rounded square launcher icon on dark/light background
    sz = rng.randrange(140, 240)
    pad = rng.randrange(16, 40)
    c = Image.new("RGB", (sz + 2 * pad, sz + 2 * pad), bg)
    d = ImageDraw.Draw(c)
    tile = (rng.randrange(20, 240), rng.randrange(20, 240), rng.randrange(20, 240))
    d.rounded_rectangle((pad, pad, pad + sz, pad + sz), radius=sz // 4, fill=tile)
    isz = int(sz * 0.72)
    ic = Image.open(rng.choice(icons)).convert("RGBA").resize((isz, isz), Image.LANCZOS)
    paste_rgba(c, ic, (pad + (sz - isz) // 2, pad + (sz - isz) // 2))
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    icons = sorted(glob.glob(f"{EMOJI_DIR}/*.png"))
    if not icons:
        raise SystemExit(f"No PNGs found in {EMOJI_DIR}")
    os.makedirs(f"{OUT}/img", exist_ok=True)
    rng = random.Random(a.seed)
    rows = []
    for i in range(a.n):
        im = make_sample(icons, rng)
        p = f"{OUT}/img/icon_{i:05d}.jpg"
        im.save(p, quality=rng.randrange(75, 95))
        rows.append(dict(path=p, **ZERO_ROW))
    with open(f"{OUT}/labels.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"Generated {len(rows)} UI/emoji/icon hard negatives from {len(icons)} Noto Emoji PNGs -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
