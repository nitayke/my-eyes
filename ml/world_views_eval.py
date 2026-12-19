"""Phone views of TEST-only no-person images (19 Dec 2026): does a student cover the world when it looks like a phone?

Images: ml/data/world_test (500 Open Images validation, no person-like label; ml/fetch_world_test.py) and
ml/data/probe_nonphoto (111: drawings, maps, icons). None of them feeds any training pack (phone_view_pack.py skips
their basenames). Views: the five phone views of ml/phone_view_pack.py (thumb, post, avatar, card, edge), two per world
image and three per probe image, deterministic per file, plus the whole image. Rendered once into
ml/out/world_views/ (cached), then scored per model in the app view; balanced rule of assets/modesty_320.json.

    ml/.venv/Scripts/python -I ml/world_views_eval.py f13=ml/out/f13_mv4s_ta_f11_ft8_30ep/best_ema.pt \
        ft8=teacher:ml/out/ft8/ft_last.pt f16=ml/out/f16/best_ema.pt
The first model is the reference for the paired difference. Scores cache: ml/out/world_views/scores_<name>.json.
"""
import glob
import json
import os
import random
import sys
import zlib

import numpy as np
from PIL import Image

os.environ.setdefault("LETTERBOX", "stretch")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phone_view_pack as pv  # noqa: E402
from locked_test import wilson  # noqa: E402

OUT = "ml/out/world_views"


def views():
    meta_p = f"{OUT}/views.json"
    if os.path.exists(meta_p):
        return json.load(open(meta_p))
    os.makedirs(f"{OUT}/img", exist_ok=True)
    probe_bucket = {}
    for l in open("ml/data/probe_nonphoto/meta.jsonl"):
        r = json.loads(l)
        probe_bucket[os.path.basename(r["path"])] = r["bucket"]
    src = [(p, "world", 2) for p in sorted(glob.glob("ml/data/world_test/img/*.jpg"))]
    src += [(p, probe_bucket.get(os.path.basename(p), "probe"), 3) for p in sorted(glob.glob("ml/data/probe_nonphoto/img/*.jpg"))]
    rows = []
    for p, bucket, n in src:
        im = Image.open(p).convert("RGB")
        rng = random.Random(zlib.crc32(("wv" + p).encode()))
        base = os.path.splitext(os.path.basename(p))[0]
        whole = f"{OUT}/img/{bucket}_{base}_whole.jpg"
        pv._to_app(im).save(whole, quality=90)
        rows.append(dict(path=whole, bucket=bucket, view="whole", src=p))
        kinds = rng.sample(list(pv.VIEWS), n)
        for k in kinds:
            q = f"{OUT}/img/{bucket}_{base}_{k}.jpg"
            pv._to_app(pv.VIEWS[k](im, rng)).save(q, quality=90)
            rows.append(dict(path=q, bucket=bucket, view=k, src=p))
    json.dump(rows, open(meta_p, "w"))
    return rows


def score(name, spec, rows):
    cache = f"{OUT}/scores_{name}.json"
    have = json.load(open(cache)) if os.path.exists(cache) else {}
    todo = [r for r in rows if r["path"] not in have]
    if todo:
        from phone_eval import student, teacher
        f = teacher(spec[8:]) if spec.startswith("teacher:") else student(spec)
        for r in todo:
            have[r["path"]] = f(Image.open(r["path"]).convert("RGB"))[:6]
        json.dump(have, open(cache, "w"))
    return np.array([have[r["path"]] for r in rows], float)


def main():
    models = [a.split("=", 1) for a in sys.argv[1:]]
    rows = views()
    thr = json.load(open("apps/android-spike/app/src/main/assets/modesty_320.json"))["thresholds"]
    cov = {}
    for name, spec in models:
        p = score(name, spec, rows)
        cov[name] = (p[:, 4] >= thr["t_nude"]) | ((p[:, 0] >= 0.40) & (p[:, 5] >= thr["t_strong"]))
    bucket = np.array([r["bucket"] for r in rows])
    view = np.array(["whole" if r["view"] == "whole" else "phone" for r in rows])
    print(f"views: {len(rows)}; balanced rule nude >= {thr['t_nude']} or (woman >= 0.40 and strong >= {thr['t_strong']})")
    groups = [(b, v) for b in sorted(set(bucket)) for v in ("whole", "phone")]
    groups += [("ALL", "phone"), ("ALL", "whole")]
    ref = models[0][0]
    rng = np.random.default_rng(0)
    for b, v in groups:
        m = (view == v) & ((bucket == b) if b != "ALL" else True)
        n = int(m.sum())
        cells = []
        for name, _ in models:
            k = int(cov[name][m].sum())
            fc, lo, hi = wilson(k, n)
            cells.append(f"{name} {k:4d} ({fc:5.1%} [{lo:.0%}-{hi:.0%}])")
        diffs = []
        for name, _ in models[1:]:
            idx = np.flatnonzero(m)
            a, c = cov[ref][idx].astype(float), cov[name][idx].astype(float)
            bs = [c[s].mean() - a[s].mean() for s in (rng.integers(0, len(idx), len(idx)) for _ in range(1000))]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            diffs.append(f"{name}-{ref} {c.mean() - a.mean():+.1%} [{lo:+.1%},{hi:+.1%}]{'*' if lo > 0 or hi < 0 else ''}")
        print(f"{b:13s} {v:5s} n={n:4d} | " + " | ".join(cells) + ("   " + "; ".join(diffs) if diffs else ""))


if __name__ == "__main__":
    main()
