"""Nudity that also asks "is anything exposed at all": the nude output of a phone model becomes (nude + a * reveal) / (1 + a) in log-odds. Both are linear in the same features, so it is only another
last layer: no new training, no change in the app; the thresholds are then calibrated again (ml/calibrate_app.py). A step of every release since 24 Dec 2026 (RESULTS.md, "nudity with a bit of reveal").

    ml/.venv/Scripts/python ml/mix_head.py ml/out/f30/f30b.pt ml/out/f30/f30c.pt [--a 0.2]     # also writes the locked scores of f30c (both views) out of f30b's, if they are cached
"""
import argparse
import glob
import json
import math
import os

import torch

R, N = 2, 4  # places of reveal and nude in ts.TARGETS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--a", type=float, default=0.2)
    a = ap.parse_args()
    sd = torch.load(a.src, map_location="cpu")
    net = sd.get("model", sd)
    for k in ("head.3.weight", "head.3.bias"):
        v = net[k].clone()
        v[N] = (v[N] + a.a * v[R]) / (1 + a.a)
        net[k] = v
    torch.save(sd, a.dst)
    print("written:", a.dst)
    src, dst = (os.path.splitext(os.path.basename(p))[0] for p in (a.src, a.dst))
    for old in glob.glob(f"ml/out/locked_v7_scores_{src}.json") + glob.glob(f"ml/out/locked_v7_inner*_{src}.json"):
        s = json.load(open(old, encoding="utf-8"))
        lg = lambda p: math.log(min(max(p, 1e-7), 1 - 1e-7) / (1 - min(max(p, 1e-7), 1 - 1e-7)))  # noqa: E731
        for v in s.values():
            v[N] = 1 / (1 + math.exp(-(lg(v[N]) + a.a * lg(v[R])) / (1 + a.a)))
        new = old.replace(f"_{src}.json", f"_{dst}.json")
        json.dump(s, open(new, "w", encoding="utf-8", newline="\n"))
        print("written:", new)


if __name__ == "__main__":
    main()
