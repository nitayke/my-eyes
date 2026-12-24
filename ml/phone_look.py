"""Puts a public photo into an imitation of a phone screen and cuts the region that the app's photo finder would hand to the model.

Why: the app's model sees regions of real screens (a card with rounded corners, a piece of its caption, a sliver of the next card, a bar over its lower part), but
only 17k of the training images are such regions; the other 400k are whole photos. The old imitation (train_student.fake_screen) is a grey frame with random letters,
drawn on Kaggle without any Hebrew font. The surroundings here never depend on the photo's labels: texts are random words, the neighbours are other training photos,
so the teachers must score the finished region (train_student.DS does it).

    ml/.venv/Scripts/python ml/phone_look.py photo_dir out.jpg     # a contact sheet to look at
"""
import glob
import io
import os
import random
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
HE = ("חדש מבצע היום שמלה ערב קיץ חורף מתכון עוגה קל מהיר לבית מטבח סלון עיצוב רעיונות איך להכין תוך דקות הכי טוב בעולם טיול לצפון חוף ים חופשה משפחה ילדים חתונה תסרוקת "
      "איפור נעליים תיק חולצה מכנסיים ג'ינס ספורט כושר בריאות חדשות ראש הממשלה הודיע הבוקר אחרי שנים רבות סוף סוף הגיע המחיר ירד משלוח חינם נמכרו ביקורות מומלץ צפו "
      "בסרטון המלא כאן עכשיו אתמול לפני יומיים שעות צפיות עוקבים שיתוף תגובות אהבתי עוד הצג הכל מידע נוסף קנה עכשיו מלאי אחרון גברים נשים מידה צבע שחור לבן כחול אדום "
      "ירוק גדול קטן ארוך קצר אוכל מסעדה קפה תל אביב ירושלים חיפה מוזיקה שיר סרט סדרה פרק עונה כדורגל משחק קבוצה ניצחון הפסד אימון מאמן רכב חשמלי טכנולוגיה טלפון "
      "מחשב אפליקציה מדריך למתחילים שלב אחר סיפור אמיתי מדהים מצחיק חמוד כלב חתול טבע פרחים גינה שקיעה הרים אגם").split()
EN = ("the best new summer dress ideas for home how to make easy recipe in minutes top 10 places visit travel guide amazing beach sunset photo stock wedding hair style "
      "tutorial makeup look outfit of day fashion week street spring winter collection sale free shipping order now review unboxing vs which one is better official video "
      "music live full episode season trailer highlights goals match final cup team player interview news today breaking president says after years finally here price drop "
      "women men kids shoes bag shirt jeans leggings gym workout fitness yoga challenge funny cute dog cat nature flowers garden mountain lake city night kitchen living "
      "room design modern luxury hotel spa food pizza cake coffee restaurant car electric phone laptop camera app beginner step by story true history art museum map world "
      "poster vintage retro classic simple diy craft wall decor").split()
SOURCES = ("Pinterest Etsy Facebook Instagram YouTube Dreamstime Shutterstock Wikipedia Amazon Walmart eBay Freepik Unsplash Pexels Alamy iStock Reddit TikTok Medium Vecteezy "
           "Britannica Behance Quora LinkedIn Target Zara").split()
DARK = [((31, 33, 37), (232, 234, 237), (189, 193, 198), (31, 33, 37)), ((15, 15, 15), (241, 241, 241), (170, 170, 170), (15, 15, 15)), ((0, 0, 0), (245, 245, 245), (160, 160, 160), (0, 0, 0)),
        ((18, 18, 18), (238, 238, 238), (165, 165, 165), (30, 30, 30)), ((40, 42, 46), (232, 234, 237), (180, 184, 190), (52, 54, 58)), ((24, 25, 26), (228, 230, 235), (176, 179, 184), (36, 37, 38))]
LIGHT = [((255, 255, 255), (20, 20, 20), (110, 110, 110), (255, 255, 255)), ((255, 255, 255), (32, 33, 36), (95, 99, 104), (255, 255, 255)), ((244, 245, 247), (25, 25, 25), (120, 120, 120), (255, 255, 255)),
         ((248, 249, 250), (32, 33, 36), (95, 99, 104), (248, 249, 250)), ((240, 242, 245), (5, 5, 5), (101, 103, 107), (255, 255, 255))]
ACCENT = [(230, 0, 35), (254, 44, 85), (255, 71, 71), (26, 115, 232), (24, 119, 242), (0, 137, 123), (255, 193, 7), (211, 47, 47), (76, 175, 80)]
_FONTS = {}


def _files():
    """(regular, bold) font files that have Hebrew letters, and Latin ones."""
    if "files" not in _FONTS:
        dirs = [HERE, os.environ.get("LOOK_FONTS", ""), os.path.join(HERE, "../apps/android-spike/app/src/main/res/font")]
        found = {os.path.basename(p): p for d in dirs if d for p in glob.glob(os.path.join(d, "*.ttf"))}
        he = [found[n] for n in ("ibm_plex_sans_hebrew_regular.ttf", "ibm_plex_sans_hebrew_medium.ttf", "ibm_plex_sans_hebrew_semibold.ttf") if n in found]
        en = [found[n] for n in ("inter_regular.ttf", "inter_medium.ttf", "inter_semibold.ttf") if n in found]
        if not he or not en:
            raise SystemExit("phone_look: the font files are missing")
        _FONTS["files"] = {"he": he, "en": en}
    return _FONTS["files"]


def font(lang, weight, size):
    """weight 0..2 = regular, medium, semibold"""
    fs = _files()[lang]
    key = (lang, min(weight, len(fs) - 1), max(7, int(size)))
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(fs[key[1]], key[2])
    return _FONTS[key]


def phrase(rng, n, lang):
    """n random words, in the order in which they are drawn (Hebrew: from the right)."""
    ws = [rng.choice(HE if lang == "he" else EN) for _ in range(n)]
    if rng.random() < 0.25:
        ws.append(str(rng.choice([2024, 2025, 10, 5, 100, 7, 24, 3])))
    if rng.random() < 0.15:
        ws = ["#" + w for w in ws] if lang == "en" else [w + "#" for w in ws]
    if lang == "he":
        return " ".join(w if w[0].isdigit() else w[::-1] for w in reversed(ws))
    s = " ".join(ws)
    return s.title() if rng.random() < 0.4 else s.capitalize()


def cover(im, w, h, rng):
    """The photo cut to w x h, as apps do. Where the shapes differ too much, at most 45% of it is cut away; the rest is a blurred or plain filling."""
    w, h = max(2, int(w)), max(2, int(h))
    f = max(w / im.width, h / im.height)
    if (w * h) / (im.width * im.height * f * f) < 0.55:
        g = min(w / im.width, h / im.height)
        s = im.resize((max(1, round(im.width * g)), max(1, round(im.height * g))), Image.BILINEAR)
        c = im.resize((6, 6), Image.BILINEAR).resize((w, h), Image.BILINEAR) if rng.random() < 0.4 else Image.new("RGB", (w, h), rng.choice([(0, 0, 0), (0, 0, 0), (255, 255, 255), (30, 30, 30)]))
        c.paste(s, ((w - s.width) // 2, (h - s.height) // 2))
        return c
    bw, bh = w / f, h / f
    x, y = rng.uniform(0.25, 0.75) * max(0.0, im.width - bw), rng.uniform(0.1, 0.75) * max(0.0, im.height - bh)
    return im.resize((w, h), Image.BILINEAR, box=(x, y, min(im.width, x + bw), min(im.height, y + bh)))


def rounded(w, h, r):
    """Mask with smooth corners."""
    m = Image.new("L", (w, h), 255)
    r = int(min(r, w // 2, h // 2))
    if r > 1:
        c = Image.new("L", (4 * r, 4 * r), 0)
        ImageDraw.Draw(c).ellipse((0, 0, 8 * r, 8 * r), fill=255)
        c = c.resize((r, r), Image.BILINEAR)
        m.paste(c, (0, 0))
        m.paste(c.transpose(Image.FLIP_LEFT_RIGHT), (w - r, 0))
        m.paste(c.transpose(Image.FLIP_TOP_BOTTOM), (0, h - r))
        m.paste(c.transpose(Image.ROTATE_180), (w - r, h - r))
    return m


def put(canvas, im, x, y, r):
    canvas.paste(im, (int(x), int(y)), rounded(im.width, im.height, r) if r > 1 else None)


def line(d, x0, x1, y, s, f, fill, right, stroke=0):
    """One line inside x0..x1, cut with dots when too long."""
    while s and d.textlength(s, font=f) > x1 - x0:
        cut = s.split(" ")
        if len(cut) < 2:
            break
        s = " ".join(cut[1:]) if right and any("א" <= c <= "ת" for c in s) else " ".join(cut[:-1])
    w = d.textlength(s, font=f)
    d.text((x1 - w if right else x0, y), s, font=f, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0) if stroke else None)


def icon(d, x, y, s, col, rng, kind=None):
    """A small outline symbol in a box of side s: bookmark, heart, dots, circle, arrow, house."""
    k, w = kind or rng.choice(["mark", "heart", "dots", "ring", "send", "home", "play"]), max(1, int(s / 11))
    if k == "mark":
        d.line([(x + .22 * s, y), (x + .78 * s, y), (x + .78 * s, y + s), (x + .5 * s, y + .74 * s), (x + .22 * s, y + s), (x + .22 * s, y)], fill=col, width=w)
    elif k == "heart":
        d.line([(x + .5 * s, y + .9 * s), (x + .05 * s, y + .42 * s), (x + .18 * s, y + .14 * s), (x + .38 * s, y + .14 * s), (x + .5 * s, y + .3 * s), (x + .62 * s, y + .14 * s),
                (x + .82 * s, y + .14 * s), (x + .95 * s, y + .42 * s), (x + .5 * s, y + .9 * s)], fill=col, width=w)
    elif k == "dots":
        for i in range(3):
            d.ellipse((x + (.08 + .34 * i) * s, y + .42 * s, x + (.24 + .34 * i) * s, y + .58 * s), fill=col)
    elif k == "ring":
        d.ellipse((x + .08 * s, y + .08 * s, x + .92 * s, y + .92 * s), outline=col, width=w)
    elif k == "send":
        d.line([(x, y + .15 * s), (x + s, y + .5 * s), (x, y + .85 * s), (x + .2 * s, y + .5 * s), (x, y + .15 * s)], fill=col, width=w)
    elif k == "home":
        d.line([(x + .05 * s, y + .5 * s), (x + .5 * s, y + .08 * s), (x + .95 * s, y + .5 * s)], fill=col, width=w)
        d.line([(x + .2 * s, y + .4 * s), (x + .2 * s, y + .95 * s), (x + .8 * s, y + .95 * s), (x + .8 * s, y + .4 * s)], fill=col, width=w)
    else:
        d.polygon([(x + .2 * s, y + .1 * s), (x + .2 * s, y + .9 * s), (x + .9 * s, y + .5 * s)], fill=col)


def overlays(ph, rng, u, right):
    """What apps draw on the photo itself: length of the video, titles, buttons, a badge."""
    d, (w, h) = ImageDraw.Draw(ph, "RGBA"), ph.size
    lang, k = ("he" if rng.random() < 0.5 else "en"), rng.random()
    if k < 0.22:  # video length
        f = font("en", 1, 21 * u)
        s = f"{rng.randrange(0, 25)}:{rng.randrange(60):02d}"
        tw, x = d.textlength(s, font=f), 8 * u if rng.random() < 0.5 else w - 8 * u - d.textlength(s, font=f) - 12 * u
        d.rounded_rectangle((x, h - 40 * u, x + tw + 12 * u, h - 10 * u), 6 * u, fill=(0, 0, 0, 200))
        d.text((x + 6 * u, h - 38 * u), s, font=f, fill=(255, 255, 255))
    elif k < 0.45:  # title over the lower part (shorts, reels)
        for i in range(int(90 * u)):
            d.line([(0, h - i), (w, h - i)], fill=(0, 0, 0, int(150 * (1 - i / (90 * u)))))
        f = font(lang, 2, 25 * u)
        n = rng.choice([1, 2, 2])
        for i in range(n):
            line(d, 14 * u, w - 14 * u, h - (34 * (n - i) + 12) * u, phrase(rng, rng.randrange(3, 7), lang), f, (255, 255, 255), right)
    elif k < 0.62:  # big caption of a video
        f, y = font(lang, 2, rng.choice([24, 30, 38]) * u), rng.uniform(0.05, 0.75) * h
        box = rng.random() < 0.4
        for i in range(rng.choice([1, 1, 2, 3])):
            s = phrase(rng, rng.randrange(1, 5), lang)
            tw, th = d.textlength(s, font=f), f.size * 1.35
            x = (w - tw) / 2
            if box:
                d.rounded_rectangle((x - 8 * u, y, x + tw + 8 * u, y + th), 6 * u, fill=(255, 255, 255, 255))
            d.text((x, y), s, font=f, fill=(15, 15, 15) if box else rng.choice([(255, 255, 255), (255, 255, 255), (255, 230, 60)]), stroke_width=0 if box else max(1, int(2 * u)), stroke_fill=(0, 0, 0))
            y += th
    elif k < 0.75:  # buttons at the side (full-screen video)
        s, x = 38 * u, w - 50 * u if rng.random() < 0.7 else 12 * u
        for i, kind in enumerate(["heart", "ring", "mark", "send"][:rng.randrange(2, 5)]):
            y = h * 0.45 + i * 72 * u
            icon(d, x, y, s, (255, 255, 255), rng, kind)
            d.text((x + 2 * u, y + s), f"{rng.randrange(1, 999)}", font=font("en", 1, 15 * u), fill=(255, 255, 255))
    else:  # small signs in the corners
        icon(d, 12 * u, 12 * u, 28 * u, (255, 255, 255), rng, rng.choice(["dots", "ring", "play", "mark"]))
        if rng.random() < 0.5:
            s, f = (rng.choice(["חדש", "מבצע", "חם"])[::-1], font("he", 1, 20 * u)) if lang == "he" else (rng.choice(["NEW", "Sale", "-50%", "Choice", "AD"]), font("en", 2, 18 * u))
            tw = d.textlength(s, font=f)
            d.rounded_rectangle((w - tw - 26 * u, 10 * u, w - 8 * u, 40 * u), 7 * u, fill=rng.choice([(255, 255, 255), (255, 255, 255)] + ACCENT))
            d.text((w - tw - 17 * u, 12 * u), s, font=f, fill=(20, 20, 20))


def player(ph, rng, u):
    """A video whose controls are on the screen: a dark veil, play and skip buttons, subtitles, the line with the time, a row of buttons; or only the big play button of a video that
    has not started. Two of the user's reports of 24 Dec 2026 are men in such frames, and no imitated screen had them."""
    d, (w, h) = ImageDraw.Draw(ph, "RGBA"), ph.size
    u, white, cy, r = min(u, h / 230), (255, 255, 255, 235), h * rng.uniform(0.44, 0.52), rng.uniform(0.05, 0.085) * max(w, h * 0.8)

    def sign(x, s, kind):
        if kind == "pause":
            for q in (-0.55, 0.2):
                d.rectangle((x + q * s, cy - 0.7 * s, x + (q + 0.35) * s, cy + 0.7 * s), fill=white)
        else:  # play, next (with a bar after it), previous (mirrored)
            m = -1 if kind == "prev" else 1
            d.polygon([(x - 0.5 * s * m, cy - 0.7 * s), (x - 0.5 * s * m, cy + 0.7 * s), (x + 0.65 * s * m, cy)], fill=white)
            if kind != "play":
                d.rectangle((x + (0.65 if m > 0 else -0.85) * s, cy - 0.7 * s, x + (0.85 if m > 0 else -0.65) * s, cy + 0.7 * s), fill=white)

    if rng.random() < 0.35:  # not started: one button, maybe the length
        k = rng.random()
        d.ellipse((w / 2 - r, cy - r, w / 2 + r, cy + r), fill=(0, 0, 0, 130) if k < 0.7 else (255, 255, 255, 225), outline=white if k < 0.3 else None, width=max(1, int(r / 12)))
        if k < 0.7:
            sign(w / 2, r * 0.55, "play")
        else:
            d.polygon([(w / 2 - 0.28 * r, cy - 0.4 * r), (w / 2 - 0.28 * r, cy + 0.4 * r), (w / 2 + 0.42 * r, cy)], fill=(20, 20, 20, 255))
        return
    d.rectangle((0, 0, w, h), fill=(0, 0, 0, rng.choice([0, 60, 90, 120, 150])))
    d.ellipse((w / 2 - r, cy - r, w / 2 + r, cy + r), fill=(0, 0, 0, rng.choice([0, 70, 110])))
    sign(w / 2, r * 0.6, rng.choice(["play", "pause"]))
    if rng.random() < 0.7:
        gap = w * rng.uniform(0.17, 0.27)
        sign(w / 2 - gap, r * 0.35, "prev")
        sign(w / 2 + gap, r * 0.35, "next")
    low = h - rng.choice([4, 14, 62, 84]) * u  # the line of the time; under it there may be a row of buttons
    if low < h - 40 * u:
        for i in range(rng.randrange(3, 6)):
            icon(d, w - (i + 1) * w * 0.09, low + 22 * u, 26 * u, white, rng, rng.choice(["dots", "send", "mark", "ring", "heart"]))
        lang = rng.choice(["he", "en"])
        d.rounded_rectangle((8 * u, low + 18 * u, 8 * u + 0.3 * w, low + 52 * u), 6 * u, fill=(40, 40, 40, 190))
        line(d, 14 * u, 0.3 * w, low + 22 * u, phrase(rng, 2, lang), font(lang, 1, 18 * u), white, lang == "he")
    at, m = rng.random(), rng.choice([0, 0.02 * w])
    d.rectangle((m, low, w - m, low + max(2, 4 * u)), fill=(200, 200, 200, 130))
    d.rectangle((m, low, m + at * (w - 2 * m), low + max(2, 4 * u)), fill=rng.choice([(230, 0, 0, 255), (230, 0, 0, 255), (255, 255, 255, 255), (30, 130, 250, 255)]))
    d.ellipse((m + at * (w - 2 * m) - 7 * u, low - 5 * u, m + at * (w - 2 * m) + 7 * u, low + 9 * u), fill=(230, 0, 0, 255))
    whole = rng.randrange(60, 3600)
    d.text((14 * u, low - 34 * u), "{}:{:02d} / {}:{:02d}".format(*divmod(int(at * whole), 60), *divmod(whole, 60)), font=font("en", 1, 20 * u), fill=white)
    if rng.random() < 0.5:  # subtitles
        lang, f = rng.choice(["he", "en"]), None
        f = font(lang, 1, rng.choice([22, 27, 32]) * u)
        for i in range(rng.choice([1, 2])):
            s = phrase(rng, rng.randrange(3, 7), lang)
            tw, y = min(d.textlength(s, font=f), w - 20 * u), low - (112 - 38 * i) * u
            d.rectangle(((w - tw) / 2 - 6 * u, y, (w + tw) / 2 + 6 * u, y + f.size * 1.3), fill=(0, 0, 0, 170))
            line(d, (w - tw) / 2, (w + tw) / 2 + 2, y, s, f, white, False)
    if rng.random() < 0.6:
        for i in range(rng.randrange(2, 5)):
            icon(d, w - (i + 1) * 52 * u, 12 * u, 28 * u, white, rng, rng.choice(["dots", "ring", "send", "mark"]))


def caption(d, x0, x1, y, end, pal, rng, u, right, others, canvas):
    """The texts under (or over) a card, from y down to `end` at most. Returns where they stop."""
    _, fg, grey, _ = pal
    kind, lang = rng.choice(["search", "search", "video", "social", "shop", "news", "none"]), "he" if rng.random() < 0.55 else "en"
    y += rng.uniform(4, 12) * u
    if kind == "search":
        inner = (x0 + 44 * u, x1 - 8 * u) if right else (x0 + 8 * u, x1 - 44 * u)
        icon(d, x0 + 8 * u if right else x1 - 32 * u, y + 2 * u, 26 * u, grey, rng, "mark")
        line(d, *inner, y, phrase(rng, rng.randrange(2, 7), lang), font(lang, 0, 25 * u), grey, right)
        line(d, *inner, y + 33 * u, rng.choice(SOURCES), font("en", 1, 23 * u), fg, right)
        return y + 72 * u
    if kind == "video":
        s = 40 * u
        ax = x1 - s - 6 * u if right else x0 + 6 * u
        if others:
            put(canvas, cover(rng.choice(others), s, s, rng), ax, y, s / 2)
        else:
            d.ellipse((ax, y, ax + s, y + s), fill=rng.choice(ACCENT))
        inner = (x0 + 34 * u, x1 - s - 16 * u) if right else (x0 + s + 16 * u, x1 - 34 * u)
        n = rng.choice([1, 2])
        for i in range(n):
            line(d, *inner, y + 29 * i * u, phrase(rng, rng.randrange(3, 8), lang), font(lang, 1, 23 * u), fg, right)
        line(d, *inner, y + 29 * n * u, f"{rng.choice(SOURCES)} · {rng.randrange(1, 900)}K", font("en", 0, 18 * u), grey, right)
        return y + (29 * n + 36) * u
    if kind == "social":
        for i in range(rng.choice([1, 2, 2])):
            line(d, x0 + 10 * u, x1 - 10 * u, y, phrase(rng, rng.randrange(2, 8), lang), font(lang, 0, 23 * u), fg, right)
            y += 30 * u
        s = 28 * u
        ax = x1 - s - 10 * u if right else x0 + 10 * u
        if others:
            put(canvas, cover(rng.choice(others), s, s, rng), ax, y + 3 * u, s / 2)
        line(d, x0 + 110 * u, x1 - s - 18 * u, y + 5 * u, rng.choice(EN) + rng.choice(EN), font("en", 0, 18 * u), grey, right)
        icon(d, x0 + 8 * u, y + 6 * u, 20 * u, grey, rng, "heart")
        d.text((x0 + 34 * u, y + 5 * u), f"{rng.randrange(1, 9999)}", font=font("en", 0, 18 * u), fill=grey)
        return y + 40 * u
    if kind == "shop":
        if rng.random() < 0.5:
            s, col = rng.choice(["Choice", "Sale", "-40%", "Top"]), rng.choice(ACCENT)
            tw = d.textlength(s, font=font("en", 2, 17 * u))
            bx = x1 - tw - 22 * u if right else x0 + 8 * u
            d.rounded_rectangle((bx, y, bx + tw + 12 * u, y + 25 * u), 5 * u, fill=col)
            d.text((bx + 6 * u, y + 2 * u), s, font=font("en", 2, 17 * u), fill=(255, 255, 255))
            y += 30 * u
        line(d, x0 + 8 * u, x1 - 8 * u, y, phrase(rng, rng.randrange(3, 8), lang), font(lang, 0, 21 * u), fg, right)
        for i in range(5):
            icon(d, (x1 - (i + 1) * 19 * u - 6 * u) if right else x0 + (8 + 19 * i) * u, y + 32 * u, 16 * u, (250, 170, 0), rng, "play")
        line(d, x0 + 8 * u, x1 - 8 * u, y + 52 * u, f"₪{rng.randrange(5, 400)}.{rng.randrange(100):02d}", font("he", 2, 31 * u), rng.choice([fg, fg, (210, 40, 40)]), right)
        return y + 96 * u
    if kind == "news":
        for i in range(rng.choice([1, 2, 3])):
            line(d, x0 + 8 * u, x1 - 8 * u, y, phrase(rng, rng.randrange(3, 8), lang), font(lang, 2, 32 * u), fg, right)
            y += 42 * u
        line(d, x0 + 8 * u, x1 - 8 * u, y, phrase(rng, rng.randrange(6, 12), lang), font(lang, 0, 21 * u), grey, right)
        return y + 34 * u
    return y


def bar(canvas, d, y, h, pal, rng, u):
    """A bar of buttons over the lower part, or a header over the upper one."""
    d.rectangle((0, y, canvas.width, y + h), fill=pal[0])
    n = rng.randrange(2, 5)
    for i in range(n):
        icon(d, canvas.width * (i + 0.5) / n - 17 * u, y + h / 2 - 17 * u, 34 * u, pal[1], rng)


def small(im, rng, pal, others):
    """A thumbnail or a profile picture with a lot of screen around it, enlarged by the app. Two thirds of the regions of real use are up to 300 px on the phone, most of
    them ~190 (24 Dec 2026). A third is drawn as our recorded screens have them: half the size and JPEG, so much more blurred than what the phone really sees."""
    half = rng.random() < 0.35
    k = 1 if half else 2  # pixels here per pixel of a 540-wide screen
    s, bg = k * rng.randrange(48, 140), pal[0]
    ph = cover(im, s, s * rng.choice([1, 1, 1, 0.75, 0.6, 1.3]), rng)
    r = s / 2 if ph.height == ph.width and rng.random() < 0.55 else k * rng.choice([0, 2, 4, 7, 10, 20])
    left, right, top, bottom = (s * rng.choice([rng.uniform(0, 0.2), rng.uniform(0.2, 1.1)]) for _ in range(4))
    c = Image.new("RGB", (int(left + ph.width + right), int(top + ph.height + bottom)), bg)
    d = ImageDraw.Draw(c)
    if left > 0.3 * s or right > 0.3 * s:  # a list: text at its side
        for i in range(rng.randrange(1, 4)):
            lang = "he" if rng.random() < 0.6 else "en"
            x0, x1 = (0, left - 8 * k) if left > right else (left + ph.width + 8 * k, c.width + 40 * k)
            line(d, x0, x1, top + (8 + 26 * i) * k, phrase(rng, 4, lang), font(lang, 1 if i == 0 else 0, k * rng.choice([15, 19, 22])), pal[1] if i == 0 else pal[2], left > right)
    put(c, ph, left, top, r)
    if others and rng.random() < 0.4:  # the next picture of the list, partly inside the region
        step = ph.height * rng.uniform(1.12, 1.6)
        for y in (top - step, top + step):
            put(c, cover(rng.choice(others), ph.width, ph.height, rng), left, y, r)
    elif bottom > 0.25 * s and rng.random() < 0.7:
        line(d, 0, c.width, top + ph.height + 5 * k, phrase(rng, 2, "he"), font("he", 0, 17 * k), pal[1], True)
    if half:
        b = io.BytesIO()
        c.save(b, "JPEG", quality=85)
        c = Image.open(b).convert("RGB")
    f = 320 / max(c.size)
    return c.resize((max(8, round(c.width * f)), max(8, round(c.height * f))), Image.BILINEAR)


STRIPS, PLAYER = 0.12, 0.1


def look(im, rng, others=()):
    """The photo `im` as a region of a phone screen; `others` = other photos for the cards around it. STRIPS of them are cut to a strip 1.9 to 5 times as wide as it is high:
    18% of the phone's regions are, and none of the imitated ones was (24 Dec 2026)."""
    c = region(im, rng, others)
    if rng.random() < STRIPS and c.width / c.height < 1.9:
        h = max(24, round(c.width / 1.9 ** rng.uniform(1.0, 2.5)))
        if h < c.height:
            y = rng.randint(0, c.height - h)
            c = c.crop((0, y, c.width, y + h))
    return c


def region(im, rng, others=()):
    pal = rng.choice(DARK if rng.random() < 0.55 else LIGHT)
    if rng.random() < 0.3:
        return small(im, rng, pal, others)
    cols = rng.choices([1, 2, 3], [0.3, 0.6, 0.1])[0]
    u = 0.55 if cols == 1 else 1.0 if cols == 2 else 1.5  # pixels here per pixel of a 720-wide screen; never fewer than the model gets from the 1080-wide phone
    cw = int({1: 720, 2: rng.uniform(325, 352), 3: 236}[cols] * u)
    gap = max(1, int(rng.choice([2, 6, 8, 10, 12, 16, 24] if cols > 1 else [0, 0, 16, 24]) * u))
    radius = rng.choice([0, 0, 4, 8, 16, 20, 28, 34]) * u
    ar = im.height / im.width
    if rng.random() < 0.5:
        ar = rng.choice([0.5625, 0.75, 1.0, 1.25, 1.333, 1.5, 1.778] if cols > 1 else [0.5625, 0.5625, 0.6667, 0.75, 1.0, 1.25])
    ch = int(cw * min(1.9, max(0.5, ar)))
    # how far the cut region reaches beyond the photo (negative = into it)
    side = [rng.uniform(0, gap) if (k := rng.random()) < 0.5 else gap + rng.uniform(0.01, 0.13) * cw if k < 0.8 else -rng.uniform(0, 0.08) * cw for _ in range(2)]
    top = rng.uniform(0, gap + 2) if (k := rng.random()) < 0.5 else rng.uniform(0.04, 0.3) * cw if k < 0.82 else -rng.uniform(0, 0.4) * ch
    low = rng.uniform(0, gap + 2) if (k := rng.random()) < 0.25 else rng.uniform(0.08, 0.42) * cw if k < 0.82 or top < 0 else -rng.uniform(0, 0.4) * ch
    left, right, top, low = int(side[0]), int(side[1]), int(top), int(low)
    rtl = rng.random() < 0.7
    c = Image.new("RGB", (max(24, cw + left + right), max(24, ch + top + low)), pal[0])
    d = ImageDraw.Draw(c)
    ph = cover(im, cw, ch, rng)
    if (k := rng.random()) < PLAYER:
        player(ph, rng, u)
    elif k < PLAYER + 0.42:
        overlays(ph, rng, u, rtl)
    if pal[3] != pal[0] or rng.random() < 0.15:  # the card is a box of its own
        d.rounded_rectangle((left - 3, top - 3, left + cw + 3, top + ch + 200), radius, fill=pal[3], outline=pal[2] if rng.random() < 0.2 else None)
    if top > 6 * u:  # the end of the card above
        if rng.random() < 0.35 and others:
            put(c, cover(rng.choice(others), cw, cw, rng), left, top - gap - cw, radius)
        else:
            t = Image.new("RGB", (cw, int(130 * u)), pal[0])
            y = int(caption(ImageDraw.Draw(t), 0, cw, 0, t.height, pal, rng, u, rtl, others, t))
            c.paste(t.crop((0, 0, cw, max(1, min(y, t.height)))), (left, int(top - 8 * u - min(y, t.height))))
    c.paste(ph, (left, top), rounded(cw, ch, radius))
    if low > 6 * u:
        y = caption(d, left, left + cw, top + ch, c.height, pal, rng, u, rtl, others, c)
        if y + 14 * u < c.height:
            if others:
                put(c, cover(rng.choice(others), cw, cw, rng), left, y + 14 * u, radius)
            else:
                d.rounded_rectangle((left, y + 14 * u, left + cw, c.height + 60), radius, fill=rng.choice(ACCENT))
    for x, wide in ((left - gap - cw, left - gap), (left + cw + gap, right - gap)):  # the cards beside it
        if cols > 1 and wide > 2:
            y = -rng.uniform(0, 0.9) * cw
            while y < c.height:
                h = int(cw * rng.uniform(0.7, 1.7))
                if others:
                    put(c, cover(rng.choice(others), cw, h, rng), x, y, radius)
                else:
                    d.rounded_rectangle((x, y, x + cw, y + h), radius, fill=rng.choice(ACCENT))
                y += h + rng.uniform(40, 120) * u
    k = rng.random()
    if k < 0.07:
        h = rng.uniform(0.12, 0.35) * cw
        bar(c, d, c.height - h, h, pal, rng, u)
    elif k < 0.11:
        h = rng.uniform(0.1, 0.25) * cw
        bar(c, d, 0, h, pal, rng, u)
    if max(c.size) < 320:
        f = 320 / max(c.size)
        c = c.resize((max(8, round(c.width * f)), max(8, round(c.height * f))), Image.BILINEAR)
    return c


if __name__ == "__main__":
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    files = rng.sample(sorted(glob.glob(os.path.join(sys.argv[1], "*.jpg"))), 35)
    ims = [Image.open(p).convert("RGB") for p in files]
    S, n = 270, 7
    sheet = Image.new("RGB", (S * n, S * 5), (90, 0, 90))
    for k, im in enumerate(ims):
        v = look(im, rng, [rng.choice(ims) for _ in range(4)])
        v.thumbnail((S - 6, S - 6))
        sheet.paste(v, ((k % n) * S, (k // n) * S))
    sheet.save(sys.argv[2], quality=88)
