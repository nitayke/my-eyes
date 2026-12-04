"""Evaluate a student checkpoint and pick its cover thresholds (on the DEV part only: thresholds
are a decision, so they never see the locked test part; dataset.EVAL_PART).

    ml/.venv/Scripts/python ml/calibrate.py ml/out/student_small/best.pt small [--write] [--recall 0.98]
Prints, per target, recall (TPR) and false-cover rate (FPR) at several thresholds and suggests one:
the highest threshold that still reaches --recall on dev (recall first, spec 2.3.3), or best
TPR - FPR when there are too few positives. --write saves them as the model's sidecar
(apps/android-spike/app/src/main/assets/modesty_320.json, read by ModestyThresholds.kt), so the app
never runs a new model with an old model's thresholds. Run it after export_tflite.py.
"""
import sys
import os

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS, feed_test  # noqa: E402
from exp0_eval import auc  # noqa: E402
from train_student import evaluate, load_net  # noqa: E402

import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("arch")
ap.add_argument("--write", action="store_true")
ap.add_argument("--recall", type=float, default=0.98)
args = ap.parse_args()
SIDECAR = "apps/android-spike/app/src/main/assets/modesty_320.json"
net = load_net(args.ckpt, args.arch)  # infers 5 or 6 outputs from the checkpoint
rows = feed_test(part="dev")
res, p = evaluate(net, rows)
best = {}
for j, t in [(j, t) for j, t in enumerate(TARGETS) if t in res]:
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
    if y.sum() >= 20:   # recall-first operating point, when dev has enough positives to estimate it
        best[t] = round(float(np.sort(pj[y])[int(np.floor((1 - args.recall) * y.sum()))]), 3)
    else:
        best[t] = -max(cands)[1]
    print(f"{t:10s} AUC {res[t]:.3f} pos {y.sum():2d}/{len(y)} | " + " | ".join(line))
print("suggested thresholds:", best)
if args.write:
    th = {k: v for k, v in best.items() if k in ("t_reveal", "t_casual", "t_woman", "t_manpart", "t_nude")}
    th["t_casual_at_l2"] = max(th.get("t_casual", 0.5), 0.7)
    json.dump(dict(model=os.path.basename(os.path.dirname(args.ckpt)), ckpt=args.ckpt, eval_part="dev",
                   recall=args.recall, thresholds=th), open(SIDECAR, "w", newline="\n"), indent=1)
    print("wrote", SIDECAR)
