"""Evaluate a student checkpoint on the feed test set and suggest thresholds for FilterService.

    ml/.venv/Scripts/python ml/calibrate.py ml/out/student_small/best.pt small
Prints, per target, recall (TPR) and false-cover rate (FPR) at several thresholds, and the
threshold with the best TPR - FPR (ties -> lower threshold: covering when unsure, spec 2.3.3).
"""
import sys
import os

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS, feed_test  # noqa: E402
from exp0_eval import auc  # noqa: E402
from train_student import Net, evaluate  # noqa: E402

net = Net(sys.argv[2])
net.load_state_dict(torch.load(sys.argv[1], map_location="cpu"))
rows = feed_test()
res, p = evaluate(net, rows)
best = {}
for j, t in enumerate(TARGETS):
    m = np.array([r.get(t) is not None for r in rows])
    y = np.array([r[t] for r in rows if r.get(t) is not None], dtype=bool)
    pj = p[m, j]
    line = []
    cands = []
    for thr in (0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        pred = pj >= thr
        tpr = (pred & y).sum() / max(y.sum(), 1)
        fpr = (pred & ~y).sum() / max((~y).sum(), 1)
        line.append(f"{thr:.1f}: TPR {tpr:.0%} FPR {fpr:.0%}")
        cands.append((tpr - fpr, -thr))
    best[t] = -max(cands)[1]
    print(f"{t:10s} AUC {res[t]:.3f} pos {y.sum():2d}/{len(y)} | " + " | ".join(line))
print("suggested thresholds:", best)
