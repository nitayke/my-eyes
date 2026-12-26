"""A second view for decisions that are too close to call (24 Dec 2026): the same region with a share of every side cut off, and the mean of the two answers in log-odds. In the app:
ModestyThresholds.isOpen and FilterService; the sidecar's look_inset (0 = off) and look_margin. The thresholds are fitted together with it (ml/calibrate_app.py --look).

    ml/.venv/Scripts/python ml/second_look.py f30b ml/out/f30/f30b.pt [--inset 0.12]      # the inner views of the locked test -> ml/out/locked_v7_inner12_f30b.json (~4 minutes)
    ml/.venv/Scripts/python ml/second_look.py f31g ml/out/f31/f31g.pt --missing            # after a new version of the locked test: both views of the rows that have no score yet are added to the model's files
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from locked_test import MANIFEST  # noqa: E402

INSET, MARGIN = 0.12, 1.5  # share of every side that is cut off; close = the decision would change if the scores moved by this much (log-odds)


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sg(v):
    return 1 / (1 + np.exp(-v))


def cache(name, inset=INSET):
    return f"ml/out/locked_v7_inner{round(100 * inset)}_{name}.json"


def inner(im, inset=INSET):
    """The middle of a picture, as Rect.inset in the app."""
    w, h = im.size
    dx, dy = int(w * inset), int(h * inset)
    return im.crop((dx, dy, max(dx + 8, w - dx), max(dy + 8, h - dy)))


def moved(t, d):
    """ModestyThresholds.moved: thresholds shifted by d in log-odds; 0, 1 and above mean "off" and stay."""
    return {k: v if v <= 0 or v >= 1 else float(sg(lg(v) + d)) for k, v in t.items() if k.startswith("t_")}


def views(cover, x0, x1, small, t, margin=MARGIN):
    """{level: the scores that the app decides on}: the first view x0, or the mean with the inner view x1 where the first is close to the thresholds t; and which regions those are."""
    if x1 is None:
        return {k: x0 for k in (1, 2, 3)}, {k: np.zeros(len(x0), bool) for k in (1, 2, 3)}
    mean, low, high = sg((lg(x0) + lg(x1)) / 2), moved(t, -margin), moved(t, margin)
    close = {k: cover(x0, small, k, low) & ~cover(x0, small, k, high) for k in (1, 2, 3)}
    return {k: np.where(c[:, None], mean, x0) for k, c in close.items()}, close


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("ckpt")
    ap.add_argument("--inset", type=float, default=INSET)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--missing", action="store_true")
    a = ap.parse_args()
    os.environ.update(OUTPUTS="zones", LETTERBOX="stretch")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from PIL import Image

    import train_student as ts
    torch.set_num_threads(a.threads)
    rows, t0, out = [json.loads(line) for line in open(MANIFEST, encoding="utf-8")], time.time(), {}
    net = ts.load_net(a.ckpt).eval().to(memory_format=torch.channels_last)

    def score(rows, inset, out):
        for q in range(0, len(rows), 48):
            b = rows[q:q + 48]
            x = torch.stack(list(ex.map(lambda r: ts.to_u8(ts.letterbox(inner(Image.open(r["path"]).convert("RGB"), inset) if inset else Image.open(r["path"]).convert("RGB"))), b))).float() / 255
            for r, z in zip(b, net(x.to(memory_format=torch.channels_last), logits=True).double().numpy()):
                out[r["sha1"]] = [round(float(v), 6) for v in sg(z)]
            if q % 1440 == 0:
                print(q, "of", len(rows), f"{time.time() - t0:.0f} s", flush=True)

    with ThreadPoolExecutor(a.threads) as ex, torch.inference_mode():
        if a.missing:
            for f, inset in ((f"ml/out/locked_v7_scores_{a.name}.json", 0), (cache(a.name, a.inset), a.inset)):
                have = json.load(open(f, encoding="utf-8"))
                old = [r for r in rows if r["sha1"] in have][:48]
                again = {}
                score(old, inset, again)
                gap = max(abs(u - v) for r in old for u, v in zip(have[r["sha1"]], again[r["sha1"]]))
                if gap > .02:
                    sys.exit(f"{f}: these scores are not of these weights (difference {gap:.3f})")
                score([r for r in rows if r["sha1"] not in have], inset, have)
                n = min(map(len, have.values()))  # some files hold the six main answers only
                have = {k: v[:n] for k, v in have.items()}
                json.dump(have, open(f, "w", encoding="utf-8", newline="\n"))
                print("filled:", f, len(have), f"| 48 known scores made again, largest difference {gap:.4f}")
            return
        score(rows, a.inset, out)
    json.dump(out, open(cache(a.name, a.inset), "w", encoding="utf-8", newline="\n"))
    print("written:", cache(a.name, a.inset))


if __name__ == "__main__":
    main()
