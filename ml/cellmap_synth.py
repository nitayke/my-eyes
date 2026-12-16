"""Synthetic phone screens with exact photo labels for the photo-cell map (ml/cellmap.py).

Real public photos (Open Images, everyday scenes; no nudity sets) pasted into generated app UIs: feeds, chats with
dark bubbles and doodle wallpapers, tight shop grids, video pages, lists with avatars, text-only pages. Most screens
are dark (the test apps are mostly dark mode, and dark UI text was the v1 failure, 7 Dec 2026). Some photos are
darkened (night shots) so dark is never a shortcut for "not a photo". Text is drawn in many scripts (Latin, Hebrew,
Arabic, Cyrillic, Greek, CJK, Devanagari, Thai): the app must work in every language.

Each screen is rendered at full resolution (1080 x 2400), then sampled every 8th pixel exactly like PhotoRegions
(nearest), and stored with its masks at that scale: photo, avatar, ignore (< 128 px images, loading placeholders).

    ml/.venv/Scripts/python ml/cellmap_synth.py ml/out/cellmap_synth 4000 [--preview 12] [--seed 0]
    ml/.venv/Scripts/python ml/cellmap_synth.py ml/out/cellmap_synth2 1000 --seed 9 --mix shapes [--part test]

--mix shapes (9 Dec 2026) adds the kinds the first synth lacked: frameless person stickers (rembg cut-outs,
ml/cutouts.py), big circles and other shapes, rotated and overlapping photos (collages, polaroids, profile
headers with an avatar over the cover photo), people cut out on promo banners, fashion models on white tiles.
Their labels are the exact shape (cells touched by the visible photo pixels), not the bounding box. Every photo
also gets kind tags (`tags` in the .npz, with an instance map `inst`), so recall can be measured per kind.
--mix doodle (14 Dec 2026) is mostly chats over dense line-art wallpapers like WhatsApp's default doodle
(v2 and ph2b marked ~63% of a real dark WhatsApp group chat as photo): edge sketches of pool photos tiled faintly
over the background, or tiles of many thin-stroke shapes; group chats get small sender avatars by the bubbles.
--part test draws photos and cut-outs only from the held-out sixth of the sources (md5 of the file name, see
ml/cutouts.py) that no train screen uses: a synthetic per-kind test set.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1080, 2400
DOWN = 8
HARD = True  # --classic turns it off: the layout mix of synth_1..4 (before the hard-negative layouts)
HARD_WEIGHTS = [2, 3, 1.5, 1.5, 1, 1, 3, 3]
POOL = glob.glob("ml/data/openimages/img/*.jpg") + glob.glob("ml/data/openimages/img_neg/*.jpg")
CUTS = []  # RGBA person cut-outs (ml/cutouts.py), set by use_part()
MIX = "classic"


def _held_out(path):
    return int(hashlib.md5(os.path.basename(path).encode()).hexdigest(), 16) % 6 == 0


def use_part(part, cut_dir="ml/out/cutouts"):
    """train: the old pool + the non-held-out people photos; test: held-out people photos only (img_train, never
    in any train pool). Cut-outs follow their source photo's split."""
    global POOL, CUTS
    extra = glob.glob("ml/data/openimages/img_train/*.jpg")
    names = {os.path.splitext(os.path.basename(p))[0] for p in extra}
    cut_all = glob.glob(f"{cut_dir}/train/*.png") + glob.glob(f"{cut_dir}/test/*.png")
    if part == "test":
        POOL = [p for p in extra if _held_out(p)]
        CUTS = [c for c in cut_all if "/test" in c.replace("\\", "/") and os.path.splitext(os.path.basename(c))[0] in names]
    else:
        POOL = POOL + [p for p in extra if not _held_out(p)]
        CUTS = [c for c in cut_all if not ("/test" in c.replace("\\", "/") and os.path.splitext(os.path.basename(c))[0] in names)]
F = "C:/Windows/Fonts/"
SCRIPTS = {  # (font file, characters); words are random runs of these
    "latin": ("arial.ttf", "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPRSTUVW0123456789"),
    "hebrew": ("arial.ttf", "אבגדהוזחטיכלמנסעפצקרשתםןץףך"),
    "arabic": ("arial.ttf", "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"),
    "cyrillic": ("arial.ttf", "абвгдежзийклмнопрстуфхцчшщыэюя"),
    "greek": ("arial.ttf", "αβγδεζηθικλμνξοπρστυφχψω"),
    "chinese": ("msyh.ttc", "的一是不了人我在有他这中大来上个国到说们为子和你地出道也时年得就那要下以生会自着去之过家学对可"),
    "japanese": ("YuGothM.ttc", "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん日本語"),
    "korean": ("malgun.ttf", "가나다라마바사아자차카타파하고노도로모보소오조초코토포호구누두루무부수우주"),
    "hindi": ("Nirmala.ttc", "कखगघचछजझटठडढणतथदधनपफबभमयरलवशसह"),
    "thai": ("LeelawUI.ttf", "กขคงจฉชซญดตถทธนบปผพฟภมยรลวศษสหอฮ"),
}
_fonts = {}


def font(script, size, bold=False):
    path = F + SCRIPTS[script][0]
    if bold and script in ("latin", "hebrew", "arabic", "cyrillic", "greek"):
        path = F + "arialbd.ttf"
    key = (path, size)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(path, size)
    return _fonts[key]


def words(rng, script, n):
    chars = SCRIPTS[script][1]
    cjk = script in ("chinese", "japanese")
    return ("" if cjk else " ").join("".join(rng.choice(chars) for _ in range(rng.randint(1 if cjk else 2, 4 if cjk else 9)))
                                     for _ in range(n))


class Screen:
    def __init__(self, rng, dark):
        self.rng, self.dark = rng, dark
        r = rng.random()
        if dark:
            base = rng.randint(0, 34)
            tint = [0, 0, 0] if r < 0.6 else [rng.randint(-6, 6) for _ in range(3)]
            self.bg = tuple(max(0, base + t) for t in tint)
            self.fg = tuple([rng.randint(205, 245)] * 3)
            self.fg2 = tuple([rng.randint(130, 175)] * 3)
            self.card = tuple(min(255, c + rng.randint(10, 32)) for c in self.bg)
        else:
            base = rng.randint(238, 255)
            self.bg = (base, base, base) if r < 0.7 else (base, min(255, base + 2), max(0, base - 8))
            self.fg = tuple([rng.randint(10, 50)] * 3)
            self.fg2 = tuple([rng.randint(95, 130)] * 3)
            self.card = tuple(max(0, c - rng.randint(6, 20)) for c in self.bg)
        self.accent = rng.choice([(29, 155, 240), (0, 168, 132), (255, 59, 48), (88, 101, 242), (255, 149, 0),
                                  (37, 211, 102), (225, 48, 108), (24, 119, 242)])
        self.script = rng.choice(list(SCRIPTS)) if rng.random() < 0.7 else rng.choice(["latin", "hebrew", "arabic"])
        self.im = Image.new("RGB", (W, H), self.bg)
        self.d = ImageDraw.Draw(self.im)
        self.photos, self.avatars, self.ignore, self.covers = [], [], [], []
        self.lab = np.zeros((3, H // DOWN, W // DOWN), np.uint8)  # photo, avatar, ignore (1/DOWN scale)
        self.inst = np.zeros((H // DOWN, W // DOWN), np.uint16)    # visible photo id (1-based), top one wins
        self.tags = []                                             # tags of photo id i+1

    # ---- labels
    def mark(self, ch, mask, l, t, tags=()):
        """Label the cells (DOWN px blocks) touched by mask (bool, full res) placed at (l, t). Photos and avatars
        below 128 px on the short side go to ignore, as in the box labels."""
        l, t = int(l), int(t)
        h, w = mask.shape
        ys, xs = np.nonzero(mask)
        if not len(ys):
            return
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if ch < 2 and min(bw, bh) < 128:
            ch, tags = 2, ()
        y0, x0 = t // DOWN, l // DOWN
        pt, pl = t - y0 * DOWN, l - x0 * DOWN
        gh, gw = (pt + h + DOWN - 1) // DOWN, (pl + w + DOWN - 1) // DOWN
        m = np.zeros((gh * DOWN, gw * DOWN), bool)
        m[pt:pt + h, pl:pl + w] = mask
        blk = m.reshape(gh, DOWN, gw, DOWN).any((1, 3))
        Y0, X0 = max(y0, 0), max(x0, 0)
        Y1, X1 = min(y0 + gh, H // DOWN), min(x0 + gw, W // DOWN)
        if Y1 <= Y0 or X1 <= X0:
            return
        blk = blk[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
        self.lab[ch, Y0:Y1, X0:X1] |= blk
        if ch < 2:
            if ch == 0:  # a photo on top of an avatar / ignore part: those cells are now this photo
                self.lab[1:, Y0:Y1, X0:X1][:, blk] = 0
            self.tags.append(sorted(set(tags) | {"avatar" if ch == 1 else "photo"}))
            self.inst[Y0:Y1, X0:X1][blk] = len(self.tags)

    def paste_src(self, w, h, src=None):
        """A random pool photo cropped to w x h (cover fit), with the night / b&w variants."""
        rng = self.rng
        src = src or Image.open(rng.choice(POOL)).convert("RGB")
        sw, sh = src.size
        sc = max(w / sw, h / sh)
        src = src.resize((max(w, int(sw * sc + 1)), max(h, int(sh * sc + 1))))
        ox, oy = rng.randint(0, src.width - w), rng.randint(0, src.height - h)
        src = src.crop((ox, oy, ox + w, oy + h))
        u = rng.random()
        if u < 0.22:
            a = np.asarray(src, np.float32) * rng.uniform(0.12, 0.45)
            src = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        elif u < 0.27:
            src = src.convert("L").convert("RGB")
        return src

    # ---- primitives
    def text(self, x, y, w, size, color=None, n=None, bold=False, script=None):
        sc = script or self.script
        f = font(sc, size, bold)
        s = words(self.rng, sc, n or self.rng.randint(2, 8))
        rtl = sc in ("hebrew", "arabic")
        tw = self.d.textlength(s, font=f)
        while tw > w and len(s) > 2:
            s = s[: int(len(s) * w / tw) - 1]
            tw = self.d.textlength(s, font=f)
        xx = x + w - tw if rtl else x
        self.d.text((xx, y), s, fill=color or self.fg, font=f)
        return int(size * 1.35)

    def paragraph(self, x, y, w, lines, size, color=None):
        for _ in range(lines):
            y += self.text(x, y, w * self.rng.uniform(0.55, 1.0), size, color, n=self.rng.randint(4, 12))
        return y

    def photo(self, box, kind="photo", round_=0):
        l, t, r, b = [int(v) for v in box]
        w, h = r - l, b - t
        if w < 8 or h < 8:
            return
        rng = self.rng
        if rng.random() < 0.04:  # loading placeholder: grey box, no content yet
            g = tuple([rng.randint(40, 70) if self.dark else rng.randint(200, 230)] * 3)
            self.d.rounded_rectangle(box, radius=round_, fill=g)
            self.ignore.append((l, t, r, b))
            self.mark(2, np.ones((h, w), bool), l, t)
            return
        src = Image.open(rng.choice(POOL)).convert("RGB")
        sw, sh = src.size
        s = max(w / sw, h / sh)
        src = src.resize((max(w, int(sw * s + 1)), max(h, int(sh * s + 1))))
        ox, oy = rng.randint(0, src.width - w), rng.randint(0, src.height - h)
        src = src.crop((ox, oy, ox + w, oy + h))
        u = rng.random()
        if u < 0.22:  # night / dim photo: dark must not mean "not a photo"
            a = np.asarray(src, np.float32) * rng.uniform(0.12, 0.45)
            src = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        elif u < 0.27:  # black and white
            src = src.convert("L").convert("RGB")
        if kind == "avatar" or round_:
            m = Image.new("L", (w, h), 0)
            md = ImageDraw.Draw(m)
            if kind == "avatar":
                md.ellipse((0, 0, w - 1, h - 1), fill=255)
            else:
                md.rounded_rectangle((0, 0, w - 1, h - 1), radius=round_, fill=255)
            self.im.paste(src, (l, t), m)
        else:
            self.im.paste(src, (l, t))
        if kind == "photo" and rng.random() < 0.3:  # title / badge printed on the thumbnail (still a photo)
            sz = rng.randint(36, 80)
            if h > sz * 2:
                yy = t + rng.randint(0, h - sz * 2)
                self.text(l + 20, yy, w - 40, sz, color=rng.choice([(255, 255, 255), (255, 230, 0), (255, 40, 40)]),
                          n=rng.randint(1, 4), bold=True)
        if kind == "photo" and rng.random() < 0.25:  # duration chip / play button
            self.d.rounded_rectangle((r - 120, b - 60, r - 12, b - 14), 8, fill=(0, 0, 0))
            self.d.text((r - 108, b - 56), "12:34", fill=(255, 255, 255), font=font("latin", 30))
        if min(w, h) < 128:
            self.ignore.append((l, t, r, b))
        else:
            (self.avatars if kind == "avatar" else self.photos).append((l, t, r, b))
        tags = ["rounded"] if round_ and kind != "avatar" else []
        self.mark(1 if kind == "avatar" else 0, np.ones((h, w), bool), l, t, tags)

    def icons(self, x, y, n, size, gap):
        for i in range(n):
            xx = x + i * (size + gap)
            c = self.fg2 if self.rng.random() < 0.7 else self.accent
            k = self.rng.randrange(4)
            box = (xx, y, xx + size, y + size)
            if k == 0:
                self.d.ellipse(box, outline=c, width=max(2, size // 12))
            elif k == 1:
                self.d.rounded_rectangle(box, radius=size // 4, outline=c, width=max(2, size // 12))
            elif k == 2:
                self.d.polygon([(xx + size // 2, y), (xx + size, y + size), (xx, y + size)], outline=c, width=3)
            else:
                self.d.line([(xx, y + size // 2), (xx + size, y + size // 2)], fill=c, width=max(3, size // 8))
                self.d.line([(xx + size // 2, y), (xx + size // 2, y + size)], fill=c, width=max(3, size // 8))

    def reactions(self, x, y, n):
        for i in range(n):
            xx = x + i * 150
            self.d.rounded_rectangle((xx, y, xx + 135, y + 56), 28, fill=self.card)
            col = self.rng.choice([(255, 204, 77), (255, 90, 90), (90, 160, 255), (255, 140, 0)])
            self.d.ellipse((xx + 10, y + 8, xx + 50, y + 48), fill=col)
            self.d.ellipse((xx + 20, y + 20, xx + 26, y + 26), fill=(60, 40, 0))
            self.d.ellipse((xx + 34, y + 20, xx + 40, y + 26), fill=(60, 40, 0))
            self.d.text((xx + 60, y + 12), str(self.rng.randint(1, 999)) + "K", fill=self.fg, font=font("latin", 30))
        return 70

    def bars(self):
        sb = self.rng.randint(60, 110)
        self.d.text((40, sb // 2 - 18), "%d:%02d" % (self.rng.randint(0, 23), self.rng.randint(0, 59)),
                    fill=self.fg, font=font("latin", 34))
        self.icons(W - 260, sb // 2 - 16, 4, 32, 26)
        nb = self.rng.randint(0, 150)
        if nb:
            self.d.rectangle((0, H - nb, W, H), fill=self.card if self.rng.random() < 0.5 else self.bg)
            self.icons(90, H - nb // 2 - 30, 4, 60, 190)
        return sb, H - nb

    def doodle2(self):
        """Dense line-art wallpaper (hard negative), as WhatsApp's default chat background: thin strokes a few
        levels off the background colour. Either a faint edge sketch of a pool photo, tiled, or tiles packed with
        many small stroked shapes."""
        import cv2
        rng = self.rng
        if self.dark:
            self.bg = tuple(rng.randint(8, 30) for _ in range(3))
        else:
            self.bg = tuple(rng.randint(200, 240) for _ in range(3))
        self.d.rectangle((0, 0, W, H), fill=self.bg)
        k = rng.randint(8, 30) if self.dark else -rng.randint(12, 40)
        c = tuple(min(255, max(0, v + k)) for v in self.bg)
        if rng.random() < 0.5:
            t = rng.randint(300, 600)
            src = Image.open(rng.choice(POOL)).convert("L").resize((t, t))
            e = cv2.Canny(np.asarray(src), rng.randint(60, 120), rng.randint(150, 250))
            e = cv2.dilate(e, np.ones((2, 2), np.uint8)) > 0
            if rng.random() < 0.5:
                e = e | e[:, ::-1]  # symmetric, more drawing-like
            tile = np.tile(e, (H // t + 1, W // t + 1))[:H, :W]
            a = np.array(self.im)
            a[tile] = c
            self.im.paste(Image.fromarray(a))
            self.d = ImageDraw.Draw(self.im)
            return
        step = rng.randint(90, 200)
        wd = rng.choice([2, 2, 3, 4])
        for yy in range(0, H, step):
            for xx in range(0, W, step):
                for _ in range(rng.randint(3, 8)):
                    x, y = xx + rng.randint(0, step - 20), yy + rng.randint(0, step - 20)
                    sz = rng.randint(14, max(16, step // 2))
                    kind = rng.randrange(6)
                    box = (x, y, x + sz, y + sz)
                    if kind == 0:
                        self.d.ellipse(box, outline=c, width=wd)
                    elif kind == 1:
                        self.d.arc(box, rng.randint(0, 180), rng.randint(200, 360), fill=c, width=wd)
                    elif kind == 2:
                        self.d.line([(x + rng.randint(0, sz), y + rng.randint(0, sz)) for _ in range(rng.randint(2, 5))],
                                    fill=c, width=wd, joint="curve")
                    elif kind == 3:
                        self.d.rounded_rectangle(box, radius=sz // 4, outline=c, width=wd)
                    elif kind == 4:
                        self.d.polygon([(x + rng.randint(0, sz), y + rng.randint(0, sz)) for _ in range(3)],
                                       outline=c, width=wd)
                    else:
                        self.d.text((x, y), rng.choice("♥♪★☂✈☕⚽✿☀✉☎⌚⚓✂"), fill=c, font=font("latin", sz))

    def doodles(self):
        c = tuple(min(255, max(0, v + self.rng.choice([-1, 1]) * self.rng.randint(8, 22))) for v in self.bg)
        for _ in range(self.rng.randint(150, 400)):
            x, y, s = self.rng.randrange(W), self.rng.randrange(H), self.rng.randint(20, 70)
            k = self.rng.randrange(3)
            if k == 0:
                self.d.ellipse((x, y, x + s, y + s), outline=c, width=3)
            elif k == 1:
                self.d.arc((x, y, x + s, y + s), 0, 200, fill=c, width=3)
            else:
                self.d.line([(x, y), (x + s, y + s // 2), (x + s // 3, y + s)], fill=c, width=3)

    # ---- layouts
    def feed(self, y0, y1):
        y = y0 + self.rng.randint(0, 40)
        while y < y1:
            av = self.rng.choice([64, 90, 110, 128, 140])
            self.photo((30, y, 30 + av, y + av), "avatar")
            self.text(60 + av, y + 8, 600, 38, bold=True)
            self.text(60 + av, y + 56, 400, 30, self.fg2)
            self.icons(W - 80, y + 20, 1, 40, 0)
            y += av + 20
            if self.rng.random() < 0.5:
                y = self.paragraph(30, y, W - 60, self.rng.randint(1, 3), self.rng.randint(32, 42))
            m = self.rng.choice([0, 0, 20, 40])
            ph = self.rng.randint(350, 1100)
            if self.rng.random() < 0.25:  # carousel / two photos side by side
                g = self.rng.randint(0, 8)
                mid = W // 2
                self.photo((m, y, mid - g // 2, y + ph))
                self.photo((mid + g - g // 2, y, W - m, y + ph))
            else:
                self.photo((m, y, W - m, y + ph), round_=self.rng.choice([0, 0, 24]))
            y += ph + 14
            if self.rng.random() < 0.6:
                y += self.reactions(30, y, self.rng.randint(1, 4))
            self.icons(30, y, 4, 52, 60)
            y += 90
            y = self.paragraph(30, y, W - 60, self.rng.randint(0, 3), 32, self.fg2) + 30
            if self.rng.random() < 0.4:
                self.d.line([(0, y), (W, y)], fill=self.card, width=3)
                y += 20

    def chat(self, y0, y1):
        if MIX in ("doodle", "hard") and self.rng.random() < 0.85:
            if MIX == "hard" and not self.dark and self.rng.random() < 0.5:
                # Telegram-style light green/pastel gradient + faint doodles
                c0 = (self.rng.randint(155, 205), self.rng.randint(195, 230), self.rng.randint(120, 175))
                c1 = (self.rng.randint(125, 180), self.rng.randint(175, 215), self.rng.randint(135, 195))
                a = np.linspace(0, 1, H)[:, None, None]
                g = np.broadcast_to(np.array(c0)[None, None] * (1 - a) + np.array(c1)[None, None] * a, (H, W, 3)).astype(np.uint8)
                self.im.paste(Image.fromarray(np.ascontiguousarray(g)))
                self.bg = tuple(int(v) for v in g[H // 2, 0])
                self.wallpaper()
            else:
                self.doodle2()
        elif self.rng.random() < 0.6:
            self.wallpaper() if self.rng.random() < 0.7 else self.doodles()
        group = MIX == "doodle" and self.rng.random() < 0.6  # sender avatars by their bubbles
        hdr = self.rng.randint(110, 170)
        self.d.rectangle((0, y0, W, y0 + hdr), fill=self.card)
        av = self.rng.choice([80, 100, 128, 140])
        self.photo((100, y0 + (hdr - av) // 2, 100 + av, y0 + (hdr - av) // 2 + av), "avatar")
        self.text(130 + av, y0 + hdr // 2 - 24, 500, 40, bold=True)
        y = y0 + hdr + 30
        mine = (0, 92, 75) if self.dark else (217, 253, 211)
        theirs = (32, 44, 51) if self.dark else (255, 255, 255)
        if self.rng.random() < 0.4:
            mine = tuple(min(255, max(0, c + self.rng.randint(-25, 25))) for c in mine)
        while y < y1 - 150:
            me = self.rng.random() < 0.5
            col = mine if me else theirs
            bw = self.rng.randint(300, 900)
            x0 = W - 30 - bw if me else 30
            if group and not me:
                sa = self.rng.choice([64, 72, 84, 96])
                self.photo((W - 20 - sa, y, W - 20 - sa + sa, y + sa) if self.rng.random() < 0.5 else (14, y, 14 + sa, y + sa),
                           "avatar")
                x0 = 30 + sa if x0 == 30 else x0
            if self.rng.random() < 0.3:  # photo / video message
                ph = self.rng.randint(240, 800)
                self.d.rounded_rectangle((x0, y, x0 + bw, y + ph + 70), 24, fill=col)
                self.photo((x0 + 8, y + 8, x0 + bw - 8, y + ph), round_=18)
                self.d.text((x0 + bw - 130, y + ph + 20), "12:4%d" % self.rng.randint(0, 9), fill=self.fg2,
                            font=font("latin", 28))
                y += ph + 80
            elif MIX == "shapes" and CUTS and self.rng.random() < 0.12:  # person sticker (frameless photo)
                sw, sh = self.sticker(x0 if not me else W - 30 - int(self.rng.randint(300, 520) * 0.7),
                                      y, self.rng.randint(280, 520))
                y += sh + 20
            elif self.rng.random() < 0.1:  # sticker without a person: not a photo
                s = self.rng.randint(180, 320)
                c = self.rng.choice([(255, 204, 77), (120, 200, 255), (255, 120, 160)])
                self.d.ellipse((x0, y, x0 + s, y + s), fill=c)
                self.d.ellipse((x0 + s // 4, y + s // 3, x0 + s // 4 + s // 8, y + s // 3 + s // 8), fill=(40, 30, 0))
                self.d.ellipse((x0 + s * 5 // 8, y + s // 3, x0 + s * 5 // 8 + s // 8, y + s // 3 + s // 8), fill=(40, 30, 0))
                self.d.arc((x0 + s // 4, y + s // 3, x0 + s * 3 // 4, y + s * 3 // 4), 20, 160, fill=(40, 30, 0), width=8)
                y += s + 20
            else:
                lines = self.rng.randint(1, 5)
                hh = lines * 52 + 50
                self.d.rounded_rectangle((x0, y, x0 + bw, y + hh), 24, fill=col)
                tc = self.fg if (self.dark or col == theirs) else (20, 20, 20)
                yy = y + 18
                for _ in range(lines):
                    yy += self.text(x0 + 24, yy, bw - 48, 38, tc)
                y += hh + 12
            if self.rng.random() < (0.65 if MIX == "hard" else 0.2):
                y += self.reactions(x0, y, self.rng.randint(3, 6) if MIX == "hard" else self.rng.randint(1, 3)) + 6
                if MIX == "hard" and self.rng.random() < 0.5:
                    y += self.reactions(x0, y, self.rng.randint(2, 4)) + 6
            y += self.rng.randint(8, 30)
        self.d.rounded_rectangle((20, y1 - 130, W - 140, y1 - 30), 50, fill=self.card)
        self.text(70, y1 - 105, 500, 36, self.fg2)
        self.d.ellipse((W - 125, y1 - 130, W - 25, y1 - 30), fill=self.accent)

    def grid(self, y0, y1):
        cols = self.rng.choice([2, 2, 3, 3, 4])
        gap = self.rng.choice([0, 2, 4, 8, 16, 24])
        m = self.rng.choice([0, 0, 16, 30])
        tw = (W - 2 * m - gap * (cols - 1)) // cols
        th = int(tw * self.rng.choice([1.0, 1.0, 1.25, 1.5, 1.78]))
        shop = self.rng.random() < 0.5
        y = y0 + self.rng.randint(0, 200)
        if self.rng.random() < 0.5:  # header with search / chips
            self.d.rounded_rectangle((30, y, W - 30, y + 100), 50, fill=self.card)
            self.text(100, y + 28, 600, 38, self.fg2)
            y += 130
            for i in range(self.rng.randint(3, 6)):
                self.d.rounded_rectangle((30 + i * 210, y, 220 + i * 210, y + 70), 35, outline=self.fg2, width=2)
                self.text(55 + i * 210, y + 16, 150, 30)
            y += 100
        y -= self.rng.randint(0, th)  # first row cut by the top bar
        while y < y1:
            for c in range(cols):
                x = m + c * (tw + gap)
                self.photo((x, max(y, y0), x + tw, min(y + th, y1)) if y + th > y0 else (0, 0, 0, 0))
            y += th + gap
            if shop:
                for c in range(cols):
                    x = m + c * (tw + gap)
                    self.text(x + 8, y + 6, tw - 16, 32)
                    self.text(x + 8, y + 50, tw // 2, 36, self.accent, n=1, bold=True, script="latin")
                y += 110

    def video(self, y0, y1):
        y = y0
        if self.rng.random() < 0.6:  # player on top
            ph = W * 9 // 16
            self.d.rectangle((0, y, W, y + ph), fill=(0, 0, 0))
            self.photo((0, y, W, y + ph))
            self.d.rectangle((0, y + ph - 8, W * self.rng.randint(10, 90) // 100, y + ph), fill=(255, 0, 0))
            y += ph + 20
            y = self.paragraph(30, y, W - 60, 2, 42) + 10
            self.icons(30, y, 6, 60, 110)
            y += 110
        while y < y1:
            if self.rng.random() < 0.5:  # full-width thumbnail + title
                th = W * 9 // 16
                self.photo((0, y, W, y + th))
                y += th + 16
                av = self.rng.choice([72, 96, 128])
                self.photo((30, y, 30 + av, y + av), "avatar")
                yy = self.paragraph(60 + av, y, W - 120 - av, 2, 38)
                self.text(60 + av, yy, 500, 30, self.fg2)
                y = max(yy + 50, y + av + 20) + 30
            else:  # list row: thumbnail left + text
                tw = self.rng.randint(300, 480)
                th = tw * 9 // 16
                self.photo((30, y, 30 + tw, y + th), round_=self.rng.choice([0, 16]))
                self.paragraph(60 + tw, y, W - 90 - tw, 3, 34)
                y += th + 40

    def people(self, y0, y1):
        y = y0 + 20
        if self.rng.random() < 0.5:  # stories row
            s = self.rng.choice([120, 140, 170])
            for i in range(6):
                x = 30 + i * (s + 40)
                self.d.ellipse((x - 6, y - 6, x + s + 6, y + s + 6), outline=self.accent, width=5)
                self.photo((x, y, x + s, y + s), "avatar")
                self.text(x, y + s + 14, s, 28)
            y += s + 80
        while y < y1:
            av = self.rng.choice([56, 72, 96, 110, 128, 150])
            self.photo((30, y, 30 + av, y + av), "avatar")
            self.text(60 + av, y + av // 2 - 50, 600, 40, bold=True)
            self.text(60 + av, y + av // 2 + 4, 700, 32, self.fg2)
            self.text(W - 160, y + 10, 130, 28, self.fg2, n=1, script="latin")
            if self.rng.random() < 0.3:
                self.d.ellipse((W - 90, y + av // 2, W - 46, y + av // 2 + 44), fill=self.accent)
            y += max(av, 120) + 36

    def text_page(self, y0, y1):
        y = y0 + 30
        while y < y1:
            k = self.rng.random()
            if k < 0.45:
                y = self.paragraph(40, y, W - 80, self.rng.randint(2, 8), self.rng.randint(32, 44)) + 30
            elif k < 0.7:  # settings rows
                self.icons(40, y + 10, 1, 56, 0)
                self.text(130, y + 6, 600, 38)
                self.text(130, y + 54, 600, 28, self.fg2)
                if self.rng.random() < 0.5:
                    on = self.rng.random() < 0.5
                    self.d.rounded_rectangle((W - 150, y + 20, W - 50, y + 70), 25, fill=self.accent if on else self.card)
                    self.d.ellipse((W - 95 if on else W - 145, y + 25, W - 55 if on else W - 105, y + 65), fill=(255, 255, 255))
                y += 130
            elif k < 0.85:  # coloured card / button with text (not a photo)
                h = self.rng.randint(120, 400)
                c = self.rng.choice([self.card, self.accent, tuple(self.rng.randint(0, 255) for _ in range(3))])
                self.d.rounded_rectangle((30, y, W - 30, y + h), 30, fill=c)
                tc = (255, 255, 255) if sum(c) < 400 else (20, 20, 20)
                self.paragraph(70, y + 30, W - 140, max(1, (h - 60) // 60), 40, tc)
                y += h + 30
            else:  # small thumbnail next to text
                s = self.rng.randint(90, 260)
                self.photo((40, y, 40 + s, y + s), round_=self.rng.choice([0, 12]))
                self.paragraph(70 + s, y, W - 110 - s, 3, 34)
                y += s + 40

    def wallpaper(self):
        """Chat wallpaper (hard negative): a flat or gradient background with a dense pattern of small shapes,
        as in Telegram and WhatsApp. Not a photo."""
        rng = self.rng
        if rng.random() < 0.5:  # vertical gradient between two tints
            if self.dark:
                c0 = tuple(rng.randint(5, 45) for _ in range(3))
                c1 = tuple(rng.randint(5, 45) for _ in range(3))
            else:
                c0 = tuple(rng.randint(150, 240) for _ in range(3))
                c1 = tuple(rng.randint(150, 240) for _ in range(3))
            a = np.linspace(0, 1, H)[:, None, None]
            g = (np.array(c0)[None, None] * (1 - a) + np.array(c1)[None, None] * a)
            g = np.broadcast_to(g, (H, W, 3)).astype(np.uint8)
            self.im.paste(Image.fromarray(np.ascontiguousarray(g)))
            self.bg = tuple(int(v) for v in g[H // 2, 0])
        sign = rng.choice([-1, 1])
        step = rng.randint(55, 130)
        for yy in range(0, H, step):
            for xx in range(0, W, step):
                base = self.im.getpixel((min(xx, W - 1), min(yy, H - 1)))
                k = rng.randint(8, 40)
                c = tuple(min(255, max(0, v + sign * k)) for v in base)
                if rng.random() < 0.15:
                    c = self.accent if self.dark else tuple(max(0, v - 50) for v in base)
                x, y, sz = xx + rng.randint(-15, 15), yy + rng.randint(-15, 15), rng.randint(18, step - 10)
                kind = rng.randrange(7)
                box = (x, y, x + sz, y + sz)
                if kind == 0:
                    self.d.ellipse(box, outline=c, width=3)
                elif kind == 1:
                    self.d.arc(box, rng.randint(0, 180), rng.randint(200, 360), fill=c, width=3)
                elif kind == 2:
                    self.d.line([(x, y), (x + sz, y + sz // 2), (x + sz // 3, y + sz)], fill=c, width=3)
                elif kind == 3:
                    self.d.rounded_rectangle(box, radius=sz // 4, outline=c, width=3)
                elif kind == 4:
                    pts = [(x + sz / 2 + sz / 2 * np.cos(t) * (1 if i % 2 else 0.45),
                            y + sz / 2 + sz / 2 * np.sin(t) * (1 if i % 2 else 0.45))
                           for i, t in enumerate(np.linspace(0, 2 * np.pi, 11)[:-1])]
                    self.d.polygon(pts, outline=c, fill=c if rng.random() < 0.3 else None)
                elif kind == 5:
                    self.d.ellipse(box, fill=c)
                else:
                    self.d.text((x, y), rng.choice("♥♪★☂✈☕⚽✿☀"), fill=c, font=font("latin", sz))

    def chat_list(self, y0, y1):
        """Dense list of chats (hard negative around the avatars): avatar, bold name, time, preview line,
        unread badge, dividers; sometimes a wallpaper or a stories row."""
        rng = self.rng
        if rng.random() < 0.2:
            self.wallpaper()
        y = y0 + 10
        self.text(40, y, 500, rng.randint(44, 60), bold=True)
        y += 90
        if rng.random() < 0.6:  # search box
            self.d.rounded_rectangle((30, y, W - 30, y + 90), 45, fill=self.card)
            self.text(100, y + 24, 500, 34, self.fg2)
            y += 120
        if rng.random() < 0.3:
            for i in range(rng.randint(3, 5)):  # filter chips
                self.d.rounded_rectangle((30 + i * 200, y, 210 + i * 200, y + 64), 32,
                                         fill=self.accent if i == 0 else self.card)
                self.text(55 + i * 200, y + 14, 130, 30)
            y += 90
        av = rng.choice([96, 110, 120, 128, 132, 140, 150])
        row = av + rng.randint(24, 60)
        div = rng.random() < 0.5
        while y < y1:
            self.photo((30, y + (row - av) // 2, 30 + av, y + (row - av) // 2 + av), "avatar")
            x = 60 + av
            self.text(x, y + row // 2 - 52, W - x - 220, rng.randint(36, 44), bold=True)
            self.text(W - 170, y + row // 2 - 48, 140, 28, self.accent if rng.random() < 0.3 else self.fg2,
                      n=1, script="latin")
            px = x
            if rng.random() < 0.15:  # tiny photo preview inside the message line
                self.photo((x, y + row // 2 + 6, x + 44, y + row // 2 + 50), round_=6)
                px += 56
            self.text(px, y + row // 2 + 6, W - px - 140, rng.randint(30, 36), self.fg2)
            if rng.random() < 0.35:
                self.d.ellipse((W - 90, y + row // 2 + 4, W - 40, y + row // 2 + 54), fill=self.accent)
                self.d.text((W - 75, y + row // 2 + 10), str(rng.randint(1, 9)), fill=(255, 255, 255),
                            font=font("latin", 30))
            y += row
            if div:
                self.d.line([(x, y - 1), (W, y - 1)], fill=self.card, width=2)

    def watermark_bg(self):
        """Diagonal repeating faint logo/text watermark on light/tinted background (like N12)."""
        rng = self.rng
        base = self.bg
        sign = 1 if self.dark else -1
        col = tuple(min(255, max(0, v + sign * rng.randint(10, 26))) for v in base)
        tok = rng.choice(["N12", "NEWS", "LIVE", "APP", "TV", "24/7"])
        fnt = font("latin", rng.randint(42, 68), bold=True)
        step_x, step_y = rng.randint(180, 260), rng.randint(140, 220)
        for yy in range(0, H, step_y):
            off = (yy // step_y % 2) * (step_x // 2)
            for xx in range(-step_x, W + step_x, step_x):
                self.d.text((xx + off, yy), tok, fill=col, font=fnt)

    def news(self, y0, y1):
        """News / shop cards (hard negative next to photos): headers, coloured banners, chips and big bold
        headlines that touch the photo, and graphic banners with no photo."""
        rng = self.rng
        if MIX == "hard" and rng.random() < 0.55:
            self.watermark_bg()
        y = y0 + rng.randint(0, 30)
        while y < y1:
            m = rng.choice([0, 0, 24, 40])
            if rng.random() < 0.25:  # graphic banner: gradient or flat colour with text, not a photo
                h = rng.randint(180, 420)
                c0 = tuple(rng.randint(0, 255) for _ in range(3))
                c1 = tuple(rng.randint(0, 255) for _ in range(3))
                if rng.random() < 0.5:
                    a = np.linspace(0, 1, W - 2 * m)[None, :, None]
                    g = np.array(c0)[None, None] * (1 - a) + np.array(c1)[None, None] * a
                    self.im.paste(Image.fromarray(np.ascontiguousarray(
                        np.broadcast_to(g, (h, W - 2 * m, 3)).astype(np.uint8))), (m, y))
                else:
                    self.d.rounded_rectangle((m, y, W - m, y + h), rng.choice([0, 24]), fill=c0)
                tc = (255, 255, 255) if sum(c0) < 400 else (20, 20, 20)
                self.paragraph(m + 40, y + 30, W - 2 * m - 80, max(1, (h - 60) // 70), rng.randint(40, 60), tc)
                y += h + rng.randint(10, 40)
                continue
            if rng.random() < 0.5:  # coloured section header touching the photo
                hh = rng.randint(60, 120)
                c = rng.choice([self.accent, self.card, (200, 0, 0), (0, 0, 0), (255, 255, 255)])
                self.d.rectangle((m, y, W - m, y + hh), fill=c)
                tc = (255, 255, 255) if sum(c) < 400 else (20, 20, 20)
                self.text(m + 30, y + hh // 2 - 24, W - 2 * m - 60, rng.randint(34, 46), tc, bold=True)
                y += hh
            elif rng.random() < 0.5:  # big bold headline right above the photo
                y = self.paragraph(m + 20, y, W - 2 * m - 40, rng.randint(1, 3), rng.randint(48, 64))
            ph = rng.randint(300, 800)
            self.photo((m, y, W - m, y + ph), round_=rng.choice([0, 0, 20]))
            if rng.random() < 0.4:  # chip / logo over the photo's bottom edge
                cy = y + ph - 30
                self.d.rounded_rectangle((m + 20, cy, m + 260, cy + 64), 20, fill=self.accent)
                self.text(m + 40, cy + 12, 200, 32, (255, 255, 255), n=1, bold=True)
            y += ph
            if rng.random() < 0.5:  # caption band glued under the photo
                hh = rng.randint(90, 220)
                self.d.rectangle((m, y, W - m, y + hh), fill=self.card)
                self.paragraph(m + 24, y + 16, W - 2 * m - 48, max(1, hh // 70), rng.randint(36, 46))
                y += hh
            else:
                y = self.paragraph(m + 20, y + 14, W - 2 * m - 40, rng.randint(1, 3), rng.randint(40, 54))
            self.text(m + 20, y + 6, 500, 28, self.fg2)
            y += rng.randint(50, 110)

    # ---- new kinds (--mix shapes, 9 Dec 2026)
    def cutout(self, h):
        """A random person cut-out (RGBA) scaled to height h."""
        im = Image.open(self.rng.choice(CUTS)).convert("RGBA")
        sc = h / im.height
        im = im.resize((max(8, int(im.width * sc)), max(8, int(h))), Image.LANCZOS)
        if self.rng.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        if self.rng.random() < 0.2:
            a = np.asarray(im).astype(np.float32)
            a[..., :3] *= self.rng.uniform(0.3, 0.6)
            im = Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGBA")
        return im

    def sticker(self, x, y, h, tags=("sticker", "frameless"), outline=None, shadow=None):
        """A frameless person (no box around it), optionally with a white sticker outline and a soft shadow.
        Label: the person's own pixels."""
        if not CUTS:
            return 0, 0
        im = self.cutout(h)
        alpha = im.getchannel("A")
        outline = self.rng.random() < 0.5 if outline is None else outline
        shadow = self.rng.random() < 0.3 if shadow is None else shadow
        k = max(4, int(h * 0.025))
        if outline or shadow:
            from PIL import ImageFilter
            grown = alpha.filter(ImageFilter.MaxFilter(2 * (k // 2) + 1)).point(lambda v: 255 if v > 60 else 0)
            if shadow:
                sh = grown.filter(ImageFilter.GaussianBlur(k)).point(lambda v: int(v * 0.5))
                self.im.paste((0, 0, 0), (int(x) + k, int(y) + k), sh)
            if outline:
                self.im.paste((255, 255, 255), (int(x), int(y)), grown)
        self.im.paste(im, (int(x), int(y)), im)
        self.mark(0, np.asarray(alpha) > 100, x, y, tags)
        return im.width, im.height

    def shape_mask(self, w, h, shape):
        m = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(m)
        if shape == "circle":
            d.ellipse((0, 0, w - 1, h - 1), fill=255)
        elif shape == "hexagon":
            d.polygon([(w * 0.25, 0), (w * 0.75, 0), (w - 1, h / 2), (w * 0.75, h - 1), (w * 0.25, h - 1), (0, h / 2)],
                      fill=255)
        elif shape == "arch":
            d.rounded_rectangle((0, 0, w - 1, h - 1 + w // 2), radius=w // 2, fill=255)
        elif shape == "blob":
            pts = []
            ph = [self.rng.uniform(0, 6.28) for _ in range(3)]
            for i in range(48):
                a = 2 * math.pi * i / 48
                rr = 0.42 + 0.06 * sum(math.sin((j + 2) * a + ph[j]) for j in range(3))
                pts.append((w / 2 + w * rr * math.cos(a), h / 2 + h * rr * math.sin(a)))
            d.polygon(pts, fill=255)
        elif shape == "heart":
            pts = [(w / 2 + w * 0.031 * 16 * math.sin(t) ** 3,
                    h * 0.42 - h * 0.031 * (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)))
                   for t in np.linspace(0, 2 * math.pi, 80)]
            d.polygon(pts, fill=255)
        elif shape == "diagonal":
            c = int(w * self.rng.uniform(0.1, 0.3))
            d.polygon([(c, 0), (w - 1, 0), (w - 1 - c, h - 1), (0, h - 1)], fill=255)
        else:
            d.rectangle((0, 0, w - 1, h - 1), fill=255)
        return m

    def shaped_photo(self, x, y, w, h, shape, ring=None, tags=()):
        """A photo inside a non-rectangular shape (big circle, hexagon, arch, blob, heart, diagonal cut)."""
        w, h = int(w), int(h)
        m = self.shape_mask(w, h, shape)
        if ring:
            from PIL import ImageFilter
            k = max(4, w // 40)
            big = Image.new("L", (w + 2 * k, h + 2 * k), 0)
            big.paste(m, (k, k))
            self.im.paste(ring, (int(x) - k, int(y) - k), big.filter(ImageFilter.MaxFilter(2 * (k // 2) + 1)))
        self.im.paste(self.paste_src(w, h), (int(x), int(y)), m)
        self.mark(0, np.asarray(m) > 128, x, y, ("shape", shape) + tuple(tags))

    def rotated_photo(self, cx, cy, w, h, angle, frame=False, tags=()):
        """A rotated photo (polaroid / collage). The white polaroid frame is not part of the label."""
        w, h = int(w), int(h)
        src = self.paste_src(w, h)
        if frame:
            b, bb = max(12, w // 18), max(40, w // 5)
            card = Image.new("RGB", (w + 2 * b, h + b + bb), (250, 250, 247))
            card.paste(src, (b, b))
            pm = Image.new("L", card.size, 0)
            pm.paste(255, (b, b, b + w, b + h))
            src = card
        else:
            pm = Image.new("L", (w, h), 255)
        full = Image.new("L", src.size, 255)
        rs = src.rotate(angle, Image.BICUBIC, expand=True)
        rm = full.rotate(angle, Image.NEAREST, expand=True)
        rp = pm.rotate(angle, Image.NEAREST, expand=True)
        x, y = int(cx - rs.width / 2), int(cy - rs.height / 2)
        if self.rng.random() < 0.4:  # drop shadow
            from PIL import ImageFilter
            sh = rm.filter(ImageFilter.GaussianBlur(10)).point(lambda v: int(v * 0.45))
            self.im.paste((0, 0, 0), (x + 10, y + 12), sh)
        self.im.paste(rs, (x, y), rm)
        self.mark(0, np.asarray(rp) > 128, x, y, ("rotated",) + (("polaroid",) if frame else ()) + tuple(tags))
        return rs.size

    def profile(self, y0, y1):
        """Profile page: cover photo, a big round avatar over the cover's bottom edge (overlap), name, bio,
        a row of big round highlights, then a tight photo grid (some tiles round or shaped)."""
        rng = self.rng
        y = y0
        if rng.random() < 0.8:
            ch = rng.randint(380, 700)
            self.photo((0, y, W, y + ch))
            y += ch
            s = rng.randint(220, 420)
            x = rng.choice([40, (W - s) // 2])
            self.shaped_photo(x, y - s // 2, s, s, "circle", ring=self.bg, tags=("big_circle", "overlap"))
            y += s // 2 + 20
        else:
            s = rng.randint(200, 380)
            self.shaped_photo(40, y + 30, s, s, "circle", tags=("big_circle",))
            self.text(80 + s, y + 60, W - 120 - s, 44, bold=True)
            y += s + 60
        self.text(40, y, 700, 46, bold=True)
        y = self.paragraph(40, y + 70, W - 80, rng.randint(1, 3), 34, self.fg2) + 30
        if rng.random() < 0.7:  # highlights: big circles in a row
            s = rng.choice([150, 180, 200, 240])
            for i in range(6):
                x = 30 + i * (s + 36)
                if x > W:
                    break
                self.d.ellipse((x - 6, y - 6, x + s + 6, y + s + 6), outline=self.fg2, width=4)
                self.shaped_photo(x, y, s, s, "circle", tags=("big_circle",))
                self.text(x, y + s + 14, s, 28)
            y += s + 80
        cols = rng.choice([2, 3, 3])
        gap = rng.choice([2, 3, 4, 8])
        tw = (W - gap * (cols - 1)) // cols
        th = int(tw * rng.choice([1.0, 1.25, 1.33]))
        while y < y1:
            for c in range(cols):
                x = c * (tw + gap)
                u = rng.random()
                if u < 0.1:
                    self.shaped_photo(x, y, tw, th, rng.choice(["circle", "hexagon", "arch", "blob"]))
                elif u < 0.2 and CUTS:  # a sticker-style post: a person on a flat colour
                    self.d.rectangle((x, y, x + tw, y + th), fill=tuple(rng.randint(0, 255) for _ in range(3)))
                    self.sticker(x + tw * 0.1, y + th * 0.1, th * 0.85, tags=("sticker", "frameless", "on_colour"))
                else:
                    self.photo((x, y, x + tw, min(y + th, y1)))
            y += th + gap

    def collage(self, y0, y1):
        """Photos scattered over a background: rotated, overlapping, some polaroids, plus person stickers and a
        cartoon sticker (not a photo), as in story editors, scrapbooks and greeting pages."""
        rng = self.rng
        if rng.random() < 0.5:
            self.wallpaper()
        elif rng.random() < 0.5:
            self.doodles()
        n = rng.randint(2, 6)
        for _ in range(n):
            w = rng.randint(260, 760)
            h = int(w * rng.choice([0.75, 1.0, 1.25, 1.5]))
            cx, cy = rng.randint(100, W - 100), rng.randint(y0 + 150, max(y0 + 151, y1 - 150))
            self.rotated_photo(cx, cy, w, h, rng.uniform(-28, 28), frame=rng.random() < 0.4, tags=("collage",))
        for _ in range(rng.randint(0, 3)):
            if CUTS:
                hh = rng.randint(260, 900)
                self.sticker(rng.randint(-100, W - 200), rng.randint(y0, max(y0 + 1, y1 - hh)), hh)
        if rng.random() < 0.6:
            for _ in range(rng.randint(1, 3)):
                self.text(rng.randint(30, 500), rng.randint(y0, y1 - 80), 600, rng.randint(50, 90),
                          color=rng.choice([(255, 255, 255), (255, 220, 0), (20, 20, 20)]), bold=True)

    def banner(self, y0, y1):
        """Promo banners and posters: gradient / flat colour, big headline, a person cut out on top of it
        (frameless, sometimes in front of a coloured circle or sticking out of the banner), a button."""
        rng = self.rng
        y = y0 + rng.randint(0, 40)
        while y < y1:
            m = rng.choice([0, 24, 40])
            h = rng.randint(380, 900)
            c0 = tuple(rng.randint(0, 255) for _ in range(3))
            c1 = tuple(rng.randint(0, 255) for _ in range(3))
            a = np.linspace(0, 1, W - 2 * m)[None, :, None]
            g = np.array(c0)[None, None] * (1 - a) + np.array(c1)[None, None] * a
            self.im.paste(Image.fromarray(np.ascontiguousarray(np.broadcast_to(g, (h, W - 2 * m, 3)).astype(np.uint8))),
                          (m, y))
            tc = (255, 255, 255) if sum(c0) < 400 else (20, 20, 20)
            right = rng.random() < 0.5
            tx = m + 40 if right else W // 2
            self.paragraph(tx, y + 40, W // 2 - 80, rng.randint(2, 4), rng.randint(48, 72), tc)
            self.d.rounded_rectangle((tx, y + h - 150, tx + 300, y + h - 60), 45, fill=tc)
            if CUTS:
                ph = int(h * rng.uniform(0.75, 1.15))
                px = W - m - int(ph * 0.75) if right else m + 10
                if rng.random() < 0.4:  # coloured disc behind the person
                    dsz = int(ph * 0.8)
                    self.d.ellipse((px, y + h - dsz - 10, px + dsz, y + h - 10), fill=c1)
                self.sticker(px, y + h - ph, ph, tags=("banner_person", "frameless"), outline=False, shadow=False)
            y += h + rng.randint(20, 80)
            if rng.random() < 0.5:
                y = self.paragraph(40, y, W - 80, rng.randint(1, 3), 36) + 30

    def shop_white(self, y0, y1):
        """Fashion shop grid: models photographed on white / light grey (a photo whose border is flat), in light
        and dark themes, with price rows; some tiles show the model without any tile edge at all."""
        rng = self.rng
        cols = rng.choice([2, 2, 3])
        gap = rng.choice([0, 4, 8, 16])
        m = rng.choice([0, 16, 24])
        tw = (W - 2 * m - gap * (cols - 1)) // cols
        th = int(tw * rng.choice([1.25, 1.33, 1.5]))
        y = y0 + rng.randint(0, 200) - rng.randint(0, th // 2)
        tile = rng.choice([(255, 255, 255), (246, 246, 246), (240, 238, 235), (250, 245, 240)])
        while y < y1:
            for c in range(cols):
                x = m + c * (tw + gap)
                if not CUTS or rng.random() < 0.3:
                    self.photo((x, max(y, y0), x + tw, min(y + th, y1)))
                    continue
                self.d.rectangle((x, y, x + tw, y + th), fill=tile)
                im = self.cutout(int(th * rng.uniform(0.8, 0.97)))
                px = x + (tw - im.width) // 2
                py = y + th - im.height - rng.randint(0, 20)
                self.im.paste(im, (px, py), im)
                # label: the whole tile (a product photo on white is a photo), clipped to the screen part shown
                self.mark(0, np.ones((th, tw), bool), x, y, ("white_bg",))
            y += th + gap
            for c in range(cols):
                x = m + c * (tw + gap)
                self.text(x + 8, y + 6, tw - 16, 30)
                self.text(x + 8, y + 48, tw // 2, 34, self.accent, n=1, bold=True, script="latin")
            y += 110

    def shapes_row(self, y0, y1):
        """Category rows and cards with shaped photos: round category icons with photos, hexagons, arches,
        stacked overlapping cards (dating / stories), avatars overlapping a photo's corner."""
        rng = self.rng
        y = y0 + 20
        while y < y1:
            k = rng.random()
            if k < 0.35:  # row of round / shaped category photos with labels
                s = rng.choice([140, 180, 220, 260])
                shape = rng.choice(["circle", "circle", "hexagon", "arch", "blob", "heart"])
                gap = rng.randint(20, 50)
                for i in range(W // (s + gap) + 1):
                    self.shaped_photo(20 + i * (s + gap), y, s, s, shape)
                    self.text(20 + i * (s + gap), y + s + 12, s, 28)
                y += s + 80
            elif k < 0.6:  # stacked cards (each card overlaps the one under it)
                w, h = rng.randint(600, 900), rng.randint(800, 1200)
                for j in range(rng.randint(2, 3), 0, -1):
                    ang = rng.uniform(-8, 8) * j
                    self.rotated_photo(W // 2 + j * 20, y + h // 2 + j * 15, w, h, ang, tags=("overlap", "stacked"))
                y += h + 120
            elif k < 0.8:  # photo with a big avatar over its corner + diagonal-cut hero
                ph = rng.randint(400, 800)
                if rng.random() < 0.5:
                    self.shaped_photo(0, y, W, ph, "diagonal")
                else:
                    self.photo((30, y, W - 30, y + ph), round_=rng.choice([0, 30]))
                s = rng.randint(150, 260)
                self.shaped_photo(rng.choice([60, W - 60 - s]), y + ph - s // 2, s, s, "circle", ring=self.bg,
                                  tags=("big_circle", "overlap"))
                y += ph + s // 2 + 60
            else:  # chat-style person sticker on the page background
                if CUTS:
                    hh = rng.randint(250, 700)
                    self.sticker(rng.randint(20, W - 400), y, hh)
                    y += hh + 40
                else:
                    y += 100
            y = self.paragraph(30, y, W - 60, rng.randint(0, 2), 34, self.fg2) + 20

    def popup(self):
        """A sheet or dialog over the content: photos under it are not visible. In --mix hard, dims the
        background screen (like AliExpress coupon modals) so dimmed UI bars are not mistaken for dark photos."""
        if self.rng.random() < 0.5:
            t = self.rng.randint(H // 3, H * 2 // 3)
            box = (0, t, W, H)
        else:
            t = self.rng.randint(400, 1200)
            box = (60, t, W - 60, t + self.rng.randint(500, 900))
        if MIX == "hard" or self.rng.random() < 0.5:
            dim = self.rng.uniform(0.30, 0.55)
            arr = (np.asarray(self.im, dtype=np.float32) * dim).clip(0, 255).astype(np.uint8)
            self.im.paste(Image.fromarray(arr))
        self.d.rounded_rectangle(box, 36, fill=self.card)
        self.paragraph(box[0] + 50, box[1] + 60, box[2] - box[0] - 100, 4, 38)
        self.d.rounded_rectangle((box[0] + 50, box[3] - 160, box[2] - 50, box[3] - 60), 50, fill=self.accent)
        self.covers.append(box)

    def render(self):
        top, bot = self.bars()
        kinds = ["feed", "chat", "grid", "video", "people", "text", "chat_list", "news"]
        weights = HARD_WEIGHTS if HARD else [3, 3, 2, 2, 1.5, 1.5, 0, 0]
        if MIX == "doodle":  # chats over line-art wallpapers dominate; the rest keeps the mix
            weights = [1, 8, 1, 0.5, 0.5, 0.5, 2, 1]
        if MIX == "hard":  # chats (wallpaper+emojis), news (watermarks+banners), grids (dimmed popups)
            weights = [1.5, 5, 3, 0.5, 0.5, 1, 1.5, 5]
        if MIX == "shapes":  # new kinds dominate; the old ones stay so the mix is not all collages
            kinds = kinds + ["profile", "collage", "banner", "shop_white", "shapes_row"]
            weights = [1, 2.5, 1, 1, 0.5, 0.5, 0.5, 1] + [3, 3, 2.5, 2.5, 3]
        kind = self.rng.choices(kinds, weights)[0]
        getattr(self, {"text": "text_page"}.get(kind, kind))(top, bot)
        # bars drawn over the content again (content scrolls under them)
        top_fill = self.rng.choice([(195, 20, 20), (20, 90, 200), (220, 90, 15), self.bg]) if MIX == "hard" and self.rng.random() < 0.4 else self.bg
        self.d.rectangle((0, 0, W, top), fill=top_fill)
        self.text(40, top // 2 - 18, 140, 34, (255, 255, 255) if top_fill != self.bg else None, n=1, script="latin")
        self.icons(W - 260, top // 2 - 16, 4, 32, 26)
        if bot < H:
            self.d.rectangle((0, bot, W, H), fill=self.card)
            self.icons(90, (bot + H) // 2 - 30, 4, 60, 190)
        if self.rng.random() < (0.35 if MIX == "hard" else 0.12):
            self.popup()
        self.covers += [(0, 0, W, top), (0, bot, W, H)]
        return kind


def masks_of(s):
    """photo, avatar, ignore masks at 1/DOWN, visible parts only (covers cut them); same cells as the old box
    rasterizer for boxes, the exact shape for stickers / circles / rotated photos."""
    m = s.lab.copy()
    for l, t, r, b in s.covers:
        m[:, t // DOWN:(b + DOWN - 1) // DOWN, l // DOWN:(r + DOWN - 1) // DOWN] = 0
        s.inst[t // DOWN:(b + DOWN - 1) // DOWN, l // DOWN:(r + DOWN - 1) // DOWN] = 0
    return m


def make(seed):
    rng = random.Random(seed)
    s = Screen(rng, dark=rng.random() < 0.65)
    kind = s.render()
    full = np.asarray(s.im)
    m = masks_of(s)
    return full[::DOWN, ::DOWN].copy(), m, kind, s.dark, s.im, s.inst, s.tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("n", type=int)
    ap.add_argument("--preview", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classic", action="store_true", help="old layout mix without chat_list / news")
    ap.add_argument("--mix", default="classic", choices=["classic", "shapes", "doodle", "hard"])
    ap.add_argument("--part", default="train", choices=["train", "test"])
    ap.add_argument("--down", type=int, default=8, choices=[4, 8])
    a = ap.parse_args()
    global HARD, MIX, DOWN
    HARD = not a.classic
    MIX = a.mix
    DOWN = a.down
    use_part(a.part)
    print(f"pool {len(POOL)} photos, {len(CUTS)} cut-outs ({a.part})", flush=True)
    os.makedirs(a.out, exist_ok=True)
    imgs = np.zeros((a.n, H // DOWN, W // DOWN, 3), np.uint8)
    masks = np.zeros((a.n, 3, H // DOWN, W // DOWN), np.uint8)
    inst = np.zeros((a.n, H // DOWN, W // DOWN), np.uint16)
    kinds, darks, tags = [], [], []
    t0 = time.time()
    for i in range(a.n):
        img, m, kind, dark, im, ins, tg = make(a.seed * 1_000_003 + i)
        imgs[i], masks[i], inst[i] = img, m, ins
        tags.append(json.dumps(tg))
        kinds.append(kind); darks.append(dark)
        if i < a.preview:
            pv = im.copy()
            d = ImageDraw.Draw(pv)
            for ch, col in ((0, (0, 255, 0)), (1, (0, 120, 255)), (2, (150, 150, 150))):  # cell outlines
                ys, xs = np.nonzero(m[ch])
                for y, x in zip(ys, xs):
                    d.rectangle((x * DOWN, y * DOWN, x * DOWN + DOWN - 1, y * DOWN + DOWN - 1), outline=col)
            pv.thumbnail((540, 1200))
            pv.save(f"{a.out}/preview_{i:02d}_{kind}.jpg", quality=80)
        if i % 500 == 499:
            print(f"{i + 1}/{a.n} ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(f"{a.out}/synth_{a.seed}.npz", imgs=imgs, masks=masks, kinds=np.array(kinds),
                        dark=np.array(darks), inst=inst, tags=np.array(tags))
    print("done", a.n, "dark share %.2f" % np.mean(darks), {k: kinds.count(k) for k in set(kinds)},
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
