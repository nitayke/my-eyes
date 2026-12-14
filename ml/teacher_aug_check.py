"""Is the online teacher right on the student's augmented views? (14 Dec 2026)

The consistent online teacher (train_student.py --teacher) labels each augmented view (crop, fake screen, downscale,
JPEG, deep zoom). f3 / D trained that way were weak on the phone set. This scores ft7 on clean images and on each
augmentation type (same functions and parameter ranges as train_student.DS), against the TRUE labels of the clean
image, on feed_test dev (L2) and nude_test + explicit_test dev (L1).

    OUTPUTS=zones ml/.venv/Scripts/python -I ml/teacher_aug_check.py [ml/out/ft7/ft_last.pt] [K=2]

Label-preserving views (flip+jitter, downscale+JPEG, fake screen, fake UI) should keep the clean AUC: a drop is
teacher error. Crops can cut the skin out, so positives may legitimately go down there; deep zoom is only
applied to negatives in training, so for it we report the share of negatives the teacher scores >= 0.5.
"""
import io
import os
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import explicit_test, feed_test, nude_test  # noqa: E402
from phone_eval import teacher  # noqa: E402
from train_student import deep_zoom, fake_screen, fake_ui_positive  # noqa: E402
from torchvision.transforms import ColorJitter  # noqa: E402

ck = next((a for a in sys.argv[1:] if "=" not in a), "ml/out/ft7/ft_last.pt")
K = int(next((a[2:] for a in sys.argv[1:] if a.startswith("K=")), 2))
from train_student import TARGETS  # noqa: E402
iR, iN = TARGETS.index("t_reveal"), TARGETS.index("t_nude")


def flip_jitter(im, rng):
    return ColorJitter(0.3, 0.3, 0.3, 0.03)(im.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() < .5 else im)


def down_jpeg(im, rng):
    w, h = im.size
    f = rng.uniform(0.3, 0.7)
    im = im.resize((max(8, int(w * f)), max(8, int(h * f)))).resize((w, h))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=rng.randrange(30, 85))
    return Image.open(b).convert("RGB")


def crop(im, rng):
    w, h = im.size
    cw, ch = int(w * rng.uniform(0.6, 1.0)), int(h * rng.uniform(0.6, 1.0))
    x, y = rng.randrange(w - cw + 1), rng.randrange(h - ch + 1)
    return im.crop((x, y, x + cw, y + ch))


VIEWS = {"clean": None, "flip+jitter": flip_jitter, "down+jpeg": down_jpeg, "fake_screen": fake_screen,
         "fake_ui": fake_ui_positive, "crop": crop, "deep_zoom": deep_zoom}


def auc(s, y):
    r = np.empty(len(s)); r[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def boot_drop(sc, sv, y, n=1000):
    """95% interval of AUC(view) - AUC(clean), paired over images."""
    rng = np.random.default_rng(0)
    d = []
    for _ in range(n):
        b = rng.choice(len(y), len(y))
        if 5 <= y[b].sum() < len(b) - 5:
            d.append(auc(sv[b], y[b]) - auc(sc[b], y[b]))
    return np.percentile(d, [2.5, 97.5])


score = teacher(ck)
sets = {"feed dev L2": (feed_test(), lambda p: max(p[iR], p[iN]), lambda r: max(r.get("t_reveal") or 0, r.get("t_nude") or 0),
                        lambda r: r.get("t_reveal") is not None or r.get("t_nude") is not None),
        "nudity dev L1": (nude_test() + explicit_test(), lambda p: p[iN], lambda r: r["t_nude"], lambda r: True)}
for name, (rows, pick, lab, ok) in sets.items():
    rows = [r for r in rows if ok(r)]
    y = np.array([bool(lab(r)) for r in rows])
    S = {v: [] for v in VIEWS}
    for j, r in enumerate(rows):
        im = Image.open(r["path"]).convert("RGB")
        for v, f in VIEWS.items():
            if f is None:
                S[v].append(pick(score(im)))
                continue
            vals = []
            for k in range(K):  # K random draws per view type, same seed for every model run
                rng = random.Random(f"{r['path']}|{v}|{k}")
                vals.append(pick(score(f(im, rng))))
            S[v].append(float(np.mean(vals)))
        if j % 100 == 0:
            print(f"{name}: {j}/{len(rows)}", flush=True)
    S = {v: np.array(s) for v, s in S.items()}
    print(f"\n== {name}: {len(y)} images, {y.sum()} positives, teacher {ck}, K={K} draws per view")
    for v, s in S.items():
        a = auc(s, y)
        line = f"{v:12s} AUC {a:.3f}"
        if v != "clean":
            lo, hi = boot_drop(S["clean"], s, y)
            line += f"  vs clean {a - auc(S['clean'], y):+.3f} [{lo:+.3f}, {hi:+.3f}]{'' if lo <= 0 <= hi else ' *'}"
        line += (f"  | mean score pos {s[y].mean():.2f} neg {s[~y].mean():.2f} | neg >= 0.5 {(s[~y] >= .5).mean():.1%}"
                 f" | pos < 0.5 {(s[y] < .5).mean():.1%}")
        print(line, flush=True)
    np.savez(f"ml/out/teacher_aug_check_{name.split()[0]}.npz", y=y, **{k.replace('+', '_'): v for k, v in S.items()})
