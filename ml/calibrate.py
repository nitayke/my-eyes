"""Evaluate a student checkpoint and pick its cover thresholds (on the DEV part only: thresholds
are a decision, so they never see the locked test part; dataset.EVAL_PART).

    ml/.venv/Scripts/python ml/calibrate.py ml/out/student_small/best.pt small [--write] [--recall 0.98]
Prints, per target, recall (TPR) and false-cover rate (FPR) at several thresholds and suggests one:
the highest threshold that still reaches that target's recall on dev (RECALL below: the cost of a miss,
docs/labeling-guide.md section 7), or best TPR - FPR when there are too few positives. --recall
overrides every target with one value. --write saves them as the model's sidecar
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
ap.add_argument("--recall", type=float, default=None)
ap.add_argument("--out", help="write the sidecar here instead of the app asset (a candidate model)")
args = ap.parse_args()
# Recall per output by severity (guide section 7). t_reveal relies on t_strong for the severe level-2 cases;
# a model without a usable t_strong keeps t_reveal at 95% (98% cost student v3 72% false covers on dev).
RECALL = dict(t_nude=0.995, t_woman=0.99, t_strong=0.98, t_reveal=0.90, t_casual=0.88, t_manpart=0.90)
SIDECAR = "apps/android-spike/app/src/main/assets/modesty_320.json"
net = load_net(args.ckpt, args.arch)  # infers 5 or 6 outputs from the checkpoint
rows = feed_test(part="dev")
res, p = evaluate(net, rows)
# v4/v4l/v5l have a 6th output trained toward 0.5 (train_student.py note): not a usable t_strong.
has_strong = "t_strong" in res and res["t_strong"] >= 0.9
if not has_strong:
    RECALL["t_reveal"] = 0.95
if args.recall is not None:
    RECALL = dict.fromkeys(RECALL, args.recall)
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
        best[t] = round(float(np.sort(pj[y])[int(np.floor((1 - RECALL[t]) * y.sum()))]), 3)
        line.append(f"@{RECALL[t]:.1%}: thr {best[t]:.3f} FPR {(pj[~y] >= best[t]).mean():.0%}")
    else:
        best[t] = -max(cands)[1]
    print(f"{t:10s} AUC {res[t]:.3f} pos {y.sum():2d}/{len(y)} | " + " | ".join(line))
print("suggested thresholds:", best)
if args.write or args.out:
    SIDECAR = args.out or SIDECAR
    keep = ("t_reveal", "t_casual", "t_woman", "t_manpart", "t_nude") + (("t_strong",) if has_strong else ())
    th = {k: v for k, v in best.items() if k in keep}
    th["t_casual_at_l2"] = max(th.get("t_casual", 0.5), 0.7)
    json.dump(dict(model=args.ckpt.replace("\\", "/").split("/")[-3 if "/out/" in args.ckpt else -2], ckpt=args.ckpt, eval_part="dev",
                   recall={k: RECALL[k] for k in keep}, thresholds=th), open(SIDECAR, "w", newline="\n"), indent=1)
    print("wrote", SIDECAR)
