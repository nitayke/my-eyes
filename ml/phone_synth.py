"""Phone-like training/test crops: real app screens from the phone as templates, public photos pasted in.

The phone test (4 Dec) showed the model failing on what real apps show: full-screen video frames with
icons and captions on top, face/lip/hand close-ups, Instagram Explore cells. Our training photos are
clean public photos. This takes the layouts of real screens (phone dumps: screen.jpg + the photo
regions the app found, scan.json) and fills every photo region with a labeled public photo. The UI
drawn over the video (white icons and captions in the bottom and right bands, TikTok/Reels style) is
kept from the template, so the crop the classifier sees looks like the app.

Labels: a photo shown whole ("contain" on a blurred copy of itself) keeps all its labels. A photo
that is cropped to fill the region ("cover") or zoomed in keeps only its 0 labels (a crop cannot add
skin or people); its 1 labels become unknown.

The templates are the user's screen: they stay on this PC. Only the generated crops are written, and
any upload of them needs the user's OK (CLAUDE.md, privacy).

    ml/.venv/Scripts/python ml/phone_synth.py apps/android-spike/tools/build/phone_test ml/data/phone_synth 4000 "*2"
    ... ml/data/ext_nude_synth 6000 "*2" --nude   # nude vs swimwear/lingerie/shirtless, for L1
Writes <out>/img/*.jpg and <out>/labels.jsonl (path, src_path, template, mode, TARGETS).
"""
import glob
import json
import os
import random
import sys
import zlib

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS, build  # noqa: E402

LONG_SIDE = 2460  # Redmi 13 screen; dump regions are in screen pixels, screen.jpg is downscaled
MIN_SIDE = 200


def templates(root, apps="*"):
    out = []
    for scan in sorted(glob.glob(os.path.join(root, apps, "*", "scan.json"))):
        d = os.path.dirname(scan)
        s = json.load(open(scan, encoding="utf-8"))
        screen = Image.open(os.path.join(d, "screen.jpg")).convert("RGB")
        k = max(screen.size) / LONG_SIDE
        regs = [[round(v * k) for v in r] for r in s.get("regions", [])
                if r[2] - r[0] >= MIN_SIDE and r[3] - r[1] >= MIN_SIDE]
        if regs:
            out.append((os.path.relpath(d, root).replace("\\", "/"), screen, regs))
    return out


def ui_mask(tpl):
    """Pixels of the template region that are UI over the video: bright, unsaturated pixels in the
    bottom 30% and right 18% bands (icons, counts, captions), grown by 1px for their outline."""
    a = np.asarray(tpl).astype(np.int16)
    lum, sat = a.mean(2), a.max(2) - a.min(2)
    m = (lum > 215) & (sat < 40)
    band = np.zeros_like(m)
    h, w = m.shape
    band[int(h * 0.70):, :] = True
    band[:, int(w * 0.82):] = True
    m &= band
    img = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    return img


def place(photo, w, h, mode, rng):
    if mode == "contain":  # whole photo over a blurred, stretched copy of itself (TikTok style)
        bg = photo.resize((w, h)).filter(ImageFilter.GaussianBlur(12))
        s = min(w / photo.width, h / photo.height)
        p = photo.resize((max(1, int(photo.width * s)), max(1, int(photo.height * s))))
        bg.paste(p, ((w - p.width) // 2, (h - p.height) // 2))
        return bg
    if mode == "zoom":  # a close-up: 15-45% of the photo's side
        f = rng.uniform(0.15, 0.45)
        cw, ch = max(8, int(photo.width * f)), max(8, int(photo.height * f))
        x, y = rng.randrange(photo.width - cw + 1), rng.randrange(photo.height - ch + 1)
        photo = photo.crop((x, y, x + cw, y + ch))
    s = max(w / photo.width, h / photo.height)  # cover
    p = photo.resize((max(w, int(photo.width * s) + 1), max(h, int(photo.height * s) + 1)))
    x, y = (p.width - w) // 2, (p.height - h) // 2
    return p.crop((x, y, x + w, y + h))


def labels(r, mode):
    out = {}
    for t in TARGETS:
        v = r.get(t)
        out[t] = v if mode == "contain" or v == 0 else None
    return out


def main():
    root, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    apps = sys.argv[4] if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else "*"  # e.g. "*2": keep the first dumps as the phone test
    rng = random.Random(7)
    tpls = templates(root, apps)
    rows = [r for r in build() if any(r.get(t) is not None for t in TARGETS) and os.path.exists(r["path"])]
    # weight toward what the phone got wrong (men in T-shirts/tank tops, modest women) and toward the
    # positives the crops must still catch; close-ups come from the zoom mode
    def bucket(r):
        if r.get("t_nude") == 1 or r.get("t_reveal") == 1:
            return "pos"
        if r.get("t_woman") == 1 and r.get("t_casual") == 0:
            return "modest"
        if r.get("t_woman") == 0 and (r.get("t_manpart") is not None or r.get("src") in ("men", "oi_men")):
            return "man"
        return "other"
    share = {"pos": 0.3, "modest": 0.25, "man": 0.25, "other": 0.2}
    nude_focus = "--nude" in sys.argv  # L1 weakness (RESULTS.md, 4 Dec): nude vs swimwear/lingerie/shirtless
    if nude_focus:
        def bucket(r):  # noqa: F811
            if r.get("t_nude") == 1:
                return "nude"
            if r.get("t_nude") == 0 and (r.get("t_reveal") == 1 or r.get("t_manpart") == 1):
                return "hard_neg"
            return "other"
        share = {"nude": 0.45, "hard_neg": 0.45, "other": 0.10}
    groups = {}
    for r in rows:
        groups.setdefault(bucket(r), []).append(r)
    print(f"{len(tpls)} templates, {len(rows)} source photos", {k: len(v) for k, v in groups.items()}, flush=True)
    keys = [k for k in share if groups.get(k)]
    pick = lambda: rng.choice(groups[rng.choices(keys, [share[k] for k in keys])[0]])  # noqa: E731
    os.makedirs(f"{out}/img", exist_ok=True)
    res = []
    for i in range(n):
        name, screen, regs = rng.choice(tpls)
        x0, y0, x1, y1 = rng.choice(regs)
        w, h = x1 - x0, y1 - y0
        r = pick()
        mode = rng.choices(["contain", "cover", "zoom"], [0.45, 0.35, 0.20])[0]
        if nude_focus and r.get("t_nude") == 1:
            mode = "contain"  # keep the positive whole so t_nude=1 stays true
        try:
            photo = Image.open(r["path"]).convert("RGB")
        except OSError:
            continue
        tpl = screen.crop((x0, y0, x1, y1))
        crop = place(photo, w, h, mode, rng)
        crop.paste(tpl, (0, 0), ui_mask(tpl))
        p = f"{out}/img/{i:05d}_{zlib.crc32(r['path'].encode()) & 0xffff:04x}.jpg"
        crop.save(p, quality=88)
        res.append({"path": p, "src_path": r["path"], "src": r.get("src"), "template": name, "mode": mode,
                    **labels(r, mode)})
    with open(f"{out}/labels.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(res)} crops to {out}")


if __name__ == "__main__":
    main()
