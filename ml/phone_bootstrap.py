"""Paired bootstrap on the phone label set from scores saved by phone_label_eval.py (SAVE=...npz).

    ml/.venv/Scripts/python -I ml/phone_bootstrap.py scores.npz BASE [N=2000]
For every other model M prints the 95% interval of M - BASE for L2 AUC and annoying covers at 90% / 95% L2 recall
(regions resampled with replacement; the same resample for both models).
"""
import sys

import numpy as np


def auc(s, y):
    r = np.empty(len(s)); r[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def ann_at(s, y, ann, rec):
    thr = np.sort(s[y])[int(np.floor((1 - rec) * y.sum() + 1e-9))]
    return (s[ann] >= thr).mean()


d = np.load(sys.argv[1])
base = sys.argv[2]
N = int(next((a[2:] for a in sys.argv[3:] if a.startswith("N=")), 2000))
y, ann = d["y2"].astype(bool), d["ann"].astype(bool)
S = {k[2:]: d[k] for k in d.files if k.startswith("s_")}
rng = np.random.default_rng(0)
B = [rng.choice(len(y), len(y), replace=True) for _ in range(N)]
B = [b for b in B if 5 <= y[b].sum() < len(b) - 5]
metrics = {"auc": lambda s, b: auc(s[b], y[b]), "ann90": lambda s, b: ann_at(s[b], y[b], ann[b], .90),
           "ann95": lambda s, b: ann_at(s[b], y[b], ann[b], .95)}
full = np.arange(len(y))
print(f"{len(y)} regions, L2 pos {y.sum()}, annoying negatives {ann.sum()}, {len(B)} resamples")
for m in S:
    if m == base:
        continue
    out = [f"{m}-{base}:"]
    for k, f in metrics.items():
        diffs = np.array([f(S[m], b) - f(S[base], b) for b in B])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        out.append(f"{k} {f(S[m], full):.3f} vs {f(S[base], full):.3f} diff {f(S[m], full) - f(S[base], full):+.3f} "
                   f"[{lo:+.3f}, {hi:+.3f}]{'' if lo <= 0 <= hi else ' *'}")
    print("  ".join(out), flush=True)
