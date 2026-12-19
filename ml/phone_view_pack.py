"""Phone-view distillation pack (19 Dec 2026): public images shown the way the app shows them, labeled by the teacher.

Why: on the user's field FP reports the teacher ft8 covers 6 of 23 and the student f13_ema 16 (ml/RESULTS.md, 19 Dec);
f15 mined disagreements on clean Open Images photos and found few, because the student errs on phone-like views
(small upscaled thumbnails, posts, avatars, link cards, edge crops) and on non-photo content (drawings, icons, maps).
This renders such views from public images, scores each view with the student (app view) and the teacher, and keeps
the disagreements as soft-label rows (ft8's 15 outputs, `pure_teacher`) for modal_train.py `--extra-pack`.

Sources (all public, already child-gated): ml/data/oi_disagree (fresh OI people photos, f15) and ml/data/nonphoto
(Commons drawings, maps, icons, graphics, skin-coloured objects; ml/fetch_nonphoto.py). No phone screen is used.

    ml/.venv/Scripts/python -I ml/phone_view_pack.py [--stages views,score,pick] [--sample-w 2.0]
Then: ml/.venv/Scripts/python -I ml/pack_extra.py ml/data/phone_views/pack.json f16_pack

Views are saved with long side 320, so the training letterbox ("pad") and the app ("stretch") see the same pixels.
"""
import argparse
import io
import json
import os
import random
import sys
import time
import zlib

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OUTPUTS", "zones")  # before any train_student import: TARGETS is read at import time
import train_student as ts  # noqa: E402

OUT = "ml/data/phone_views"
STUDENT = "ml/out/f13_mv4s_ta_f11_ft8_30ep/best_ema.pt"
TEACHER = "ml/out/ft8/ft_last.pt"
ALL_OUT = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong",
           "z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up", "z_chest", "z_upper_arm", "z_knee"]
SIZE = 320
HEB = "אבגדהוזחטיכלמנסעפצקרשת "


def _jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


def _jpeg(im, rng, lo=45, hi=88):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=rng.randrange(lo, hi))
    return Image.open(b).convert("RGB")


def _to_app(im):
    """The app stretches a region so its long side is SIZE (Modesty.fillTile)."""
    f = SIZE / max(im.size)
    return im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.BILINEAR)


def _shrink(im, rng, lo=90, hi=260):
    s = rng.randrange(lo, hi)
    im = im.copy()
    im.thumbnail((s, s))
    return _jpeg(im, rng)


def _text(d, x, y, rng, fg, n=(6, 30)):
    d.text((x, y), "".join(rng.choice(HEB) for _ in range(rng.randrange(*n))), fill=fg, font=ts.FONT)


def view_thumb(im, rng):  # grid / feed thumbnail: small on screen, upscaled by the app
    return _shrink(im, rng)


def view_post(im, rng):  # feed post: header with avatar, caption lines; shown at phone width or smaller
    return _shrink(ts.fake_screen(im, rng), rng, 160, 420)


def view_avatar(im, rng):  # chat-list / story avatar: small circle, often with a letter or name next to it
    sz = rng.randrange(70, 150)
    w, h = im.size
    s = min(w, h)
    sq = im.crop(((w - s) // 2, (h - s) // 3, (w - s) // 2 + s, (h - s) // 3 + s)).resize((sz, sz))
    mask = Image.new("L", (sz, sz), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, sz - 1, sz - 1), fill=255)
    bg = (255, 255, 255) if rng.random() < 0.5 else (10, 10, 10)
    fg = (20, 20, 20) if bg[0] > 128 else (235, 235, 235)
    pad = rng.randrange(6, 30)
    extra = rng.randrange(0, 120)
    c = Image.new("RGB", (sz + 2 * pad + extra, sz + 2 * pad), bg)
    c.paste(sq, (pad, pad), mask)
    if extra > 30:
        _text(ImageDraw.Draw(c), sz + 2 * pad, pad + sz // 3, rng, fg, (2, 10))
    return _jpeg(c, rng)


def view_card(im, rng):  # link preview / ad card: thumbnail beside headline text
    for _ in range(10):
        c = ts.fake_ui_positive(im, rng)
        if c.size[0] > c.size[1] or rng.random() < 0.3:
            break
    return _jpeg(c, rng)


def view_edge(im, rng):  # photo cut by the screen edge, with an app bar on the other side
    w, h = im.size
    if rng.random() < 0.5:
        k = rng.uniform(0.35, 0.8)
        im = im.crop((0, 0, w, int(h * k))) if rng.random() < 0.5 else im.crop((0, int(h * (1 - k)), w, h))
        bar = int(im.height * rng.uniform(0.1, 0.3))
        bg = (250, 250, 250) if rng.random() < 0.6 else (20, 20, 20)
        c = Image.new("RGB", (im.width, im.height + bar), bg)
        top = rng.random() < 0.5
        c.paste(im, (0, bar if top else 0))
        d = ImageDraw.Draw(c)
        for x in range(10, im.width - 20, max(30, im.width // 6)):
            d.ellipse((x, (bar // 2 if top else im.height + bar // 2) - 6, x + 12,
                       (bar // 2 if top else im.height + bar // 2) + 6), outline=(128, 128, 128))
        im = c
    else:
        k = rng.uniform(0.4, 0.8)
        im = im.crop((0, 0, int(w * k), h)) if rng.random() < 0.5 else im.crop((int(w * (1 - k)), 0, w, h))
    return _shrink(im, rng, 140, 400)


VIEWS = {"thumb": view_thumb, "post": view_post, "avatar": view_avatar, "card": view_card, "edge": view_edge}
P_PEOPLE = {"thumb": 0.3, "post": 0.2, "avatar": 0.2, "card": 0.15, "edge": 0.15}
P_NONPHOTO = {"thumb": 0.45, "post": 0.15, "avatar": 0.1, "card": 0.15, "edge": 0.15}


def _test_names():
    """Basenames of the no-person test images (probe_nonphoto, world_test): their Commons/OI files never feed the pack."""
    import glob
    return {os.path.basename(p) for d in ("ml/data/probe_nonphoto", "ml/data/world_test") for p in glob.glob(f"{d}/img/*.jpg")}


def sources():
    test = _test_names()
    src = []
    for r in _jsonl("ml/data/oi_disagree/scores.jsonl"):
        if os.path.exists(r["path"]):
            src.append(dict(path=r["path"], src="oi", bucket=r.get("kind", "oi"), n=1))
    for r in _jsonl("ml/data/nonphoto/meta.jsonl"):
        if os.path.exists(r["path"]) and os.path.basename(r["path"]) not in test:
            src.append(dict(path=r["path"], src="nonphoto", bucket=r["bucket"], n=3))
    return src


def stage_views():
    os.makedirs(f"{OUT}/img", exist_ok=True)
    meta_p = f"{OUT}/views.jsonl"
    done = {r["path"] for r in _jsonl(meta_p)}
    src = sources()
    t0, made = time.time(), 0
    with open(meta_p, "a", encoding="utf-8", newline="\n") as f:
        for s in src:
            base = os.path.splitext(os.path.basename(s["path"]))[0]
            rng = random.Random(zlib.crc32(s["path"].encode()))
            probs = P_NONPHOTO if s["src"] == "nonphoto" else P_PEOPLE
            for k in range(s["n"]):
                p = f"{OUT}/img/{s['src']}_{base}_{k}.jpg"
                kind = rng.choices(list(probs), weights=list(probs.values()))[0]
                if p in done:
                    continue
                try:
                    im = Image.open(s["path"]).convert("RGB")
                    v = _to_app(VIEWS[kind](im, rng))
                except Exception as e:  # noqa: BLE001
                    print("skip", s["path"], e)
                    continue
                v.save(p, quality=90)
                f.write(json.dumps(dict(path=p, src_path=s["path"], src=s["src"], bucket=s["bucket"], view=kind)) + "\n")
                made += 1
    print(f"views: {made} new ({len(src)} sources) in {time.time() - t0:.0f}s -> {meta_p}", flush=True)


def stage_score():
    import torch
    import torchvision.transforms as T
    from transformers import SiglipVisionModel
    train_student = ts
    train_student.SIZE = SIZE
    rows = _jsonl(f"{OUT}/views.jsonl")
    done = {r["path"] for r in _jsonl(f"{OUT}/scores.jsonl")}
    todo = [r for r in rows if r["path"] not in done]
    print(f"score: {len(todo)} of {len(rows)} views to score", flush=True)
    if not todo:
        return
    net = train_student.load_net(STUDENT)
    net.eval()

    class Net(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.enc = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
            self.head = torch.nn.Linear(self.enc.config.hidden_size, n)

        def forward(self, x):
            return self.head(self.enc(pixel_values=x).pooler_output)

    sd = torch.load(TEACHER, map_location="cpu")
    sd = sd.get("model", sd)
    tnet = Net(sd["head.weight"].shape[0])
    tnet.load_state_dict(sd)
    tnet.eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    t0 = time.time()
    with open(f"{OUT}/scores.jsonl", "a", encoding="utf-8", newline="\n") as f, torch.no_grad():
        for k in range(0, len(todo), 32):
            part = todo[k:k + 32]
            ims = [Image.open(r["path"]).convert("RGB") for r in part]
            # views already have long side SIZE: the training letterbox ("pad") == the app's stretch here
            ps = net(torch.stack([train_student.to_tensor(train_student.letterbox(im)) for im in ims])).numpy()
            pt = torch.sigmoid(tnet(torch.stack([tf(im) for im in ims]))).numpy()
            for r, a, b in zip(part, ps, pt):
                f.write(json.dumps(dict(r, s=[round(float(v), 4) for v in a[:6]],
                                        t=[round(float(v), 4) for v in b[:len(ALL_OUT)]])) + "\n")
            f.flush()
            n = k + len(part)
            if n % 640 < 32:
                print(f"  scored {n}/{len(todo)} ({n / (time.time() - t0):.1f} img/s)", flush=True)


def covers(p):  # the app's balanced level-2 rule (assets/modesty_320.json, 18 Dec 2026)
    return p[4] >= 0.12 or (p[0] >= 0.40 and p[5] >= 0.35)


def stage_pick(sample_w, margin):
    W, N, S = 0, 4, 5
    test = _test_names()
    rows = [r for r in _jsonl(f"{OUT}/scores.jsonl") if os.path.basename(r["src_path"]) not in test]
    over, under, other = [], [], []
    for r in rows:
        s, t = r["s"], r["t"]
        if covers(s) and t[S] <= 0.15 and t[N] <= 0.06:
            over.append(r)          # the student covers what the teacher clears (the field FPs)
        elif (t[S] >= 0.5 and s[S] < 0.30) or (t[N] >= 0.3 and s[N] < 0.12):
            under.append(r)         # the student misses what the teacher calls revealing / nude (keep recall)
        elif max(abs(s[S] - t[S]), abs(s[N] - t[N]), abs(s[W] - t[W])) >= margin:
            other.append(r)
    pick = over + under + other
    pack = [dict(path=r["path"], trusted=False, pure_teacher=True, sample_w=sample_w,
                 **{f"soft_{k}": r["t"][j] for j, k in enumerate(ALL_OUT)}) for r in pick]
    json.dump(pack, open(f"{OUT}/pack.json", "w", encoding="utf-8"))
    print(f"pick: {len(rows)} scored -> over {len(over)}, under {len(under)}, other |diff|>={margin} {len(other)}; "
          f"pack {len(pack)} rows (sample_w {sample_w}) -> {OUT}/pack.json", flush=True)
    by = {}
    for r in rows:
        key = (r["src"] if r["src"] == "oi" else r["bucket"], r["view"])
        a = by.setdefault(key, [0, 0, 0])
        a[0] += 1
        a[1] += covers(r["s"])
        a[2] += covers(r["t"][:6])
    print("covered by student / teacher per (source, view):")
    for (b, v), (n, cs, ct) in sorted(by.items()):
        print(f"  {b:13s} {v:7s} {n:6d}  S {cs / n:6.1%}  T {ct / n:6.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="views,score,pick")
    ap.add_argument("--sample-w", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=0.35)
    a = ap.parse_args()
    st = a.stages.split(",")
    if "views" in st:
        stage_views()
    if "score" in st:
        stage_score()
    if "pick" in st:
        stage_pick(a.sample_w, a.margin)


if __name__ == "__main__":
    main()
