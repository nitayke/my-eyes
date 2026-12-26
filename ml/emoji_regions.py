"""Regions of chat screens that show emojis and nobody: the phone models see skin in the hands and faces (27 Dec 2026: three of the user's 65 reports are one and the same folded-hands emoji on WhatsApp's dark
background; f30g covers 9.5% of the people and hand emojis on dark at level 2). Nobody wants an emoji covered, at any level.

    ml/.venv/Scripts/python ml/emoji_regions.py get                    # pictures: iamcal/emoji-data, Apple's look at 160 px (WhatsApp's is almost the same) and Google's at 136 px -> ml/data/emoji
    ml/.venv/Scripts/python ml/emoji_regions.py make OUT 3 [--seed 1]  # 3 regions of every emoji -> OUT/*.png, OUT/fit.json, OUT/test.json (rows for ml/head_feats.py)
    ml/.venv/Scripts/python ml/emoji_regions.py pack OUT 4 [--seed 7]  # only the emojis of the fit part -> OUT/emoji_0.bin + OUT/rows_emoji.json, a pack for ml/train_long.py ("nobody": the teachers are not asked)

fit / test: a quarter of the emojis, all skin tones of one together, is only in the test. License of the pictures: Apple's and Google's (Apache 2.0) own; training and tests only, never in the app."""
import argparse
import collections
import concurrent.futures
import io
import json
import os
import random
import time
import urllib.request
import zlib

from PIL import Image, ImageDraw, ImageFont

ROOT, BASE = "ml/data/emoji", "https://raw.githubusercontent.com/iamcal/emoji-data/master/"
DARK = [(0, 0, 0), (11, 20, 26), (31, 44, 51), (0, 92, 75), (17, 27, 33), (24, 25, 26), (36, 37, 38)]
LIGHT = [(255, 255, 255), (239, 234, 226), (217, 253, 211), (240, 242, 245), (228, 230, 235)]
WORDS = "בוקר טוב תודה רבה מזל טוב שבת שלום איזה יופי אמן בהצלחה לילה טוב מתי מגיעים אני בדרך סבבה הכל טוב ok thanks good morning see you soon wow amen".split()
FONT = next((p for p in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if os.path.exists(p)), None)


def get():
    read = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=30).read()  # noqa: E731
    os.makedirs(ROOT, exist_ok=True)
    if not os.path.exists(f"{ROOT}/emoji.json"):
        open(f"{ROOT}/emoji.json", "wb").write(read(BASE + "emoji.json"))
    want = []
    for e in json.load(open(f"{ROOT}/emoji.json", encoding="utf-8")):
        body, rnd = e["category"] in ("People & Body", "Smileys & Emotion"), random.Random(zlib.crc32(e["short_name"].encode()))
        for look, size, tones in (("apple", 160, .5), ("google", 136, .25)):
            if not e.get(f"has_img_{look}") or not (body or rnd.random() < (.25 if look == "apple" else 0)):
                continue
            want.append((look, size, e["image"], e["category"], e["short_name"]))
            want += [(look, size, v["image"], e["category"], e["short_name"]) for k, v in (e.get("skin_variations") or {}).items() if "-" not in k and rnd.random() < tones]
    for look in ("apple", "google"):
        os.makedirs(f"{ROOT}/{look}", exist_ok=True)

    def one(w):
        p = f"{ROOT}/{w[0]}/{w[2]}"
        for k in range(3):
            if os.path.exists(p) and os.path.getsize(p) > 100:
                return dict(path=p, category=w[3], name=w[4])
            try:
                open(p, "wb").write(read(f"{BASE}img-{w[0]}-{w[1]}/{w[2]}"))
            except Exception as ex:
                if os.path.exists(p):
                    os.remove(p)
                if "404" in str(ex):
                    return None
                time.sleep(2 + 3 * k)
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        got = [r for r in ex.map(one, want) if r]
    json.dump(got, open(f"{ROOT}/pictures.json", "w", encoding="utf-8", newline="\n"), ensure_ascii=False)
    print(len(got), "pictures of", len({r["name"] for r in got}), "emojis", collections.Counter(r["path"].split("/")[3] for r in got))


def region(e, others, r):
    """One region with the emoji `e`: alone, in a row, in a chip of the reaction bar, or behind a line of text; cut the way the app's finder cuts, with a lot of room or through its neighbours."""
    dark = r.random() < .65
    back = r.choice(DARK if dark else LIGHT)
    s, kind = r.randint(44, 170), r.choices(("alone", "row", "chip", "text"), (4, 2, 2, 2))[0]
    pic = lambda p, q: Image.open(p).convert("RGBA").resize((q, q), Image.LANCZOS)  # noqa: E731
    W, H = 6 * s, 4 * s
    im = Image.new("RGB", (W, H), back)
    d, x, y = ImageDraw.Draw(im), (W - s) // 2, (H - s) // 2
    ink = (233, 237, 239) if dark else (17, 27, 33)
    if kind == "row":
        for k in range(-3, 4):
            if k and r.random() < .7:
                o = pic(e if r.random() < .5 else r.choice(others)["path"], s)
                im.paste(o, (x + k * int(s * 1.08), y), o)
    if kind == "chip":
        chip = tuple(min(255, max(0, c + (22 if dark else -14))) for c in back)
        for k in (-1, 0, 1, 2):
            a = x + int(k * s * 2.1)
            d.rounded_rectangle((a - s * .45, y - s * .4, a + s * 1.45, y + s * 1.4), s * .9, fill=chip)
            if k and r.random() < .5:
                d.arc((a + s * .2, y + s * .2, a + s * .8, y + s * .8), r.randint(0, 180), r.randint(200, 360), fill=ink, width=max(2, s // 18))
            elif k:
                o = pic(r.choice(others)["path"], s)
                im.paste(o, (a, y), o)
    if kind == "text" and FONT:
        f = ImageFont.truetype(FONT, max(12, int(s * r.uniform(.5, .8))))
        for row in (-1, 0, 1):
            t = " ".join(r.choice(WORDS) for _ in range(r.randint(2, 5)))
            d.text((x + s + 6, y + row * s * 1.2) if row == 0 else (x - s * r.uniform(0, 2), y + row * s * 1.2), t, font=f, fill=ink)
    o = pic(e, s)
    im.paste(o, (x, y), o)
    w, h = int(s * r.uniform(1.05, 3.4)), int(s * r.uniform(1.05, 3.4))
    a, b = r.randint(max(0, x + s - w), min(x, W - w)), r.randint(max(0, y + s - h), min(y, H - h))
    if r.random() < .15:  # cut through the emoji
        a = min(W - w, a + int(s * r.uniform(.1, .4)))
    im = im.crop((a, b, a + w, b + h))
    return im.resize((max(8, w // 2), max(8, h // 2)), Image.BILINEAR) if r.random() < .5 else im


def make(out, n, seed):
    pics = json.load(open(f"{ROOT}/pictures.json", encoding="utf-8"))
    test = {r["name"] for r in pics if zlib.crc32(b"split " + r["name"].encode()) % 4 == 0}
    rows = {"fit": [], "test": []}
    os.makedirs(out, exist_ok=True)
    for part in rows:
        mine = [r for r in pics if (r["name"] in test) == (part == "test")]
        for r in mine:
            rnd = random.Random(f"{seed} {r['path']}")
            for k in range(n):
                p = f"{out}/{part}_{r['path'].split('/')[3]}_{os.path.basename(r['path'])[:-4]}_{k}.png"
                region(r["path"], mine, rnd).save(p)
                rows[part].append(dict(path=p, group="emoji", id="emoji " + r["name"], category=r["category"], t_woman=0, t_casual=0, t_reveal=0, t_manpart=0, t_nude=0, t_strong=0))
        json.dump(rows[part], open(f"{out}/{part}.json", "w", encoding="utf-8", newline="\n"))
    print({k: len(v) for k, v in rows.items()}, "regions;", len(test), "emojis only in the test;", round(sum(os.path.getsize(r["path"]) for v in rows.values() for r in v) / 1e6, 1), "MB")


def pack(out, n, seed):
    from levels import ZONES
    pics = json.load(open(f"{ROOT}/pictures.json", encoding="utf-8"))
    mine = [r for r in pics if zlib.crc32(b"split " + r["name"].encode()) % 4]
    os.makedirs(out, exist_ok=True)
    rows, at, zero = [], 0, dict.fromkeys(["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong", *ZONES], 0)
    with open(f"{out}/emoji_0.bin", "wb") as f:
        for r in mine:
            rnd, people = random.Random(f"{seed} {r['path']}"), r["category"] == "People & Body"
            for k in range(n * 3 if people else n):  # hands and faces are what the phone models see skin in
                b = io.BytesIO()
                region(r["path"], mine, rnd).save(b, "JPEG", quality=rnd.randint(80, 95))
                f.write(b.getvalue())
                rows.append(dict(path=f"/kaggle/tmp/phone_synth_emoji/{r['path'].split('/')[3]}_{os.path.basename(r['path'])[:-4]}_{k}.jpg", src="emoji", nobody=True, trusted=True, sample_w=2.0, img=["emoji_0.bin", at, b.tell()], **zero))
                at += b.tell()
    json.dump(rows, open(f"{out}/rows_emoji.json", "w", encoding="utf-8", newline="\n"))
    print(len(rows), "regions of", len({r["name"] for r in mine}), f"emojis, {at / 1e6:.0f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["get", "make", "pack"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("n", nargs="?", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    get() if a.what == "get" else (make if a.what == "make" else pack)(a.out, a.n, a.seed)
