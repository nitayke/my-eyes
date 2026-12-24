"""Phone models on the user's real use, next to the locked test (PC only; nobody looks at the pictures, only scores are read):
1. 834 photo regions of 118 full-size screens (routine captures), fed as the phone feeds them, with the five teachers as judges;
2. the user's false-cover reports that have an image.
Every model at the app's thresholds, and at its own thresholds that keep as many of the teachers' covers as the reference (one shift in log-odds for all thresholds).

    python ml/real_use.py f30=ml/out/f30/last_ema.pt [--ref f29f]
"""
import json
import os
import sys
import time

os.environ.update(OUTPUTS="zones", LETTERBOX="stretch")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

import train_student as ts  # noqa: E402

OUT = "ml/out/real_use"
REF = "ml/out/f29_kaggle/feat/last_ema.pt"
T = ("ft8", "ft10", "ft11", "ft12", "ft13")
W = np.array([[1, 1, 1, 1, 1, 1]] + [[1, 2, 2, 1, 1, 1]] * 4, float)


def regions():
    """The frozen list (24 Dec 2026): boxes of the app's finder on full-size screens and the teachers' logits."""
    f = f"{OUT}/regions.json"
    if not os.path.exists(f):
        rows = sum((json.load(open(f"ml/out/sharp_{k}.json")) for k in range(3)), [])
        z = {n: json.load(open(f"ml/out/usage_{n}.json")) for n in T}
        where = {n[:-4]: f"ml/data/routine_screens/{i}/{n}" for i in ("1648e67e", "7b7e2664") for n in os.listdir(f"ml/data/routine_screens/{i}")}
        os.makedirs(OUT, exist_ok=True)
        json.dump([dict(file=where[r["id"]], box=r["box"], pkg=r["pkg"], teachers={n: z[n][k] for n in T}) for k, r in enumerate(rows)], open(f, "w"))
    return json.load(open(f))


def mean_teacher(rows):
    z = np.array([[r[n] for n in T] for r in rows]).transpose(1, 0, 2)
    return 1 / (1 + np.exp(-(np.clip(z, -7.6, 7.6) * (W / W.sum(0))[:, None]).sum(0)))


def as_the_phone(c):
    """Canvas.drawBitmap with FILTER_BITMAP: one bilinear sample per output pixel, no antialiasing."""
    k = 320 / max(c.shape[1:])
    h, w = max(1, int(c.shape[1] * k)), max(1, int(c.shape[2] * k))
    x = torch.zeros(3, 320, 320)
    x[:, :h, :w] = F.interpolate(c[None], size=(h, w), mode="bilinear", align_corners=False, antialias=False)[0]
    return x


def scores(name, ckpt, rows, reports):
    """Six outputs on both sets, kept in OUT (delete the file to score again)."""
    f = f"{OUT}/{name}.json"
    if not os.path.exists(f):
        net, out, last, full = ts.load_net(ckpt).eval(), [], None, None
        with torch.inference_mode():
            for k in range(0, len(rows), 16):
                x = []
                for r in rows[k:k + 16]:
                    if r["file"] != last:
                        full, last = ts.to_tensor(Image.open(r["file"]).convert("RGB")), r["file"]
                    x0, y0, x1, y1 = r["box"]
                    x.append(as_the_phone(full[:, y0:y1, x0:x1]))
                out += net(torch.stack(x))[:, :6].tolist()
            rep = [net(ts.to_tensor(ts.letterbox(Image.open(q["file"]).convert("RGB")))[None])[0, :6].tolist() for q in reports]
        json.dump(dict(ckpt=ckpt, regions=out, reports=rep), open(f, "w"))
    d = json.load(open(f))
    return np.array(d["regions"]), np.array(d["reports"])


def rule(s, small, shift=0.0, th=(0.05, 0.15, 0.265, 0.6)):
    """ModestyThresholds.coverKind at level 2; shift moves all its thresholds in log-odds."""
    a, b, c, d = (1 / (1 + np.exp(-(np.log(t / (1 - t)) + shift))) for t in th)
    return np.where(s[:, 0] >= 0.3, s[:, 4] >= a, s[:, 4] >= b) | ((s[:, 0] >= 0.4) & (s[:, 5] >= np.where(small, d, c)))


def main():
    t0, ref, models = time.time(), "f29f", {"f29f": REF}
    torch.set_num_threads(4)
    for v in sys.argv[1:]:
        if v.startswith("--ref="):
            ref = v[6:]
        else:
            n, c = v.split("=", 1)
            models[n] = c
    rows = regions()
    reports = json.load(open("ml/out/reports_all_rows.json"))
    kept = json.load(open("ml/out/reports_all_scores.json"))
    side = np.array([max(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1]) for r in rows])
    small, small_r = side <= 302, np.array([max(q["box"][2] - q["box"][0], q["box"][3] - q["box"][1]) <= 302 for q in reports])  # in the phone's pixels; the files are half as large
    t, t_r = mean_teacher([r["teachers"] for r in rows]), mean_teacher([kept[q["file"]] for q in reports])
    judge, judge_r = rule(t, small), rule(t_r, small_r)
    print(f"{len(rows)} regions of real use, the teachers cover {judge.sum()} (small ones {judge[small].sum()} of {small.sum()}); {len(reports)} reports, the teachers cover {judge_r.sum()}")
    S = {n: scores(n, c, rows, reports) for n, c in models.items()}
    goal = (rule(S[ref][0], small) & judge).sum()
    for n, (s, r) in S.items():
        def line(shift):
            c, cr = rule(s, small, shift), rule(r, small_r, shift)
            return f"covers {c.sum()}, of the teachers' {(c & judge).sum()}, needless {(c & ~judge).sum()} (small {(c & ~judge & small).sum()}) | reports {cr.sum()}, needless {(cr & ~judge_r).sum()}"
        same = max((d for d in np.arange(-4, 4.01, 0.05) if (rule(s, small, d) & judge).sum() >= goal), default=-4.0)
        near = 1000 * (t * np.log(np.clip(t, 1e-4, 1) / np.clip(s, 1e-4, 1)) + (1 - t) * np.log(np.clip(1 - t, 1e-4, 1) / np.clip(1 - s, 1e-4, 1))).mean(1)
        print(f"{n:10s} app's thresholds: {line(0.0)}\n{'':10s} keeping {goal} of the teachers' covers (thresholds {same:+.2f}): {line(same)}\n{'':10s} distance from the teachers: small {near[small].mean():.1f}, larger {near[~small].mean():.1f}")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
