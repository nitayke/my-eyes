"""Evaluate a student checkpoint and pick its cover thresholds (on the DEV part only: thresholds
are a decision, so they never see the locked test part; dataset.EVAL_PART).

    ml/.venv/Scripts/python ml/calibrate.py ml/out/student_small/best.pt small [--write] [--recall 0.98]
Prints, per target, recall (TPR) and false-cover rate (FPR) at several thresholds and suggests one:
the highest threshold that still reaches that target's recall on dev (RECALL below: the cost of a miss,
docs/labeling-guide.md section 7), or best TPR - FPR when there are too few positives. --recall
overrides every target with one value. --write saves them as the model's sidecar
(apps/android-spike/app/src/main/assets/modesty_320.json, read by ModestyThresholds.kt), so the app
never runs a new model with an old model's thresholds. Run it after export_tflite.py.

    ml/.venv/Scripts/python ml/calibrate.py <ckpt> <arch> --presets
Sensitivity presets (the app's settings, spec 3.3.9.1): keeps the sidecar's "thresholds" (the balanced default)
and writes "presets" = {strict, relaxed}, each calibrated on dev at PRESET_RECALL and clamped to the default
(strict never looser, relaxed never stricter); since 16 Dec 2026 relaxed also relaxes t_nude (spec 3.3.9.1).
"""
import sys
import os

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS, feed_test, nude_test  # noqa: E402
from exp0_eval import auc  # noqa: E402
from train_student import evaluate, load_net  # noqa: E402

import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("arch")
ap.add_argument("--write", action="store_true")
ap.add_argument("--recall", type=float, default=None)
ap.add_argument("--nude-recall", type=float, default=0.98,
                help="target recall for t_nude on nude_test(dev) (default 0.98; avoids noisy 37-pos feed_test)")
ap.add_argument("--nude-from-feed", action="store_true",
                help="legacy: calibrate t_nude on feed_test(dev) instead of nude_test(dev)")
ap.add_argument("--out", help="write the sidecar here instead of the app asset (a candidate model)")
ap.add_argument("--presets", action="store_true",
                help="add sensitivity presets (strict/relaxed) to the existing sidecar; its thresholds stay as they are")
args = ap.parse_args()
# Sensitivity presets: recall targets on dev. Strict = more recall for every output (the full recall-first targets,
# e.g. t_nude 0.98 = 72% hard-negative false covers, t_woman 0.99 = 61%, were unusable on f6)
# relaxed = fewer annoying covers (since 16 Dec 2026 also relaxes t_nude per user decision, spec 3.3.9.1).
PRESET_RECALL = dict(
    strict=dict(t_nude=0.95, t_woman=0.97, t_strong=0.92, t_reveal=0.92, t_casual=0.90, t_manpart=0.92),
    relaxed=dict(t_nude=0.93, t_woman=0.80, t_strong=0.75, t_reveal=0.70, t_casual=0.70, t_manpart=0.75),
)
# Recall per output by severity (guide section 7). t_reveal relies on t_strong for the severe level-2 cases;
# a model without a usable t_strong keeps t_reveal at 95% (98% cost student v3 72% false covers on dev).
RECALL = dict(t_nude=args.nude_recall, t_woman=0.99, t_strong=0.98, t_reveal=0.90, t_casual=0.88, t_manpart=0.90)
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
nude_cal = "feed_test(dev)"
if not args.nude_from_feed and "t_nude" in res:
    nrows = nude_test(part="dev")
    nres, np_ = evaluate(net, nrows)
    nj = TARGETS.index("t_nude")
    ny = np.array([r["t_nude"] for r in nrows], dtype=bool)
    ns = np_[:, nj]
    nrec = RECALL["t_nude"]
    best["t_nude"] = round(float(np.sort(ns[ny])[int(np.floor((1 - nrec) * ny.sum()))]), 3)
    nude_cal = "nude_test(dev)"
    print(f"t_nude (nude_test dev) AUC {nres['t_nude']:.3f} pos {ny.sum():3d}/{len(ny)} | "
          f"@{nrec:.1%}: thr {best['t_nude']:.3f} hard-neg FPR {(ns[~ny] >= best['t_nude']).mean():.0%}")
print("suggested thresholds:", best)


def at_recall(scores_pos, rec):
    return round(float(np.sort(scores_pos)[int(np.floor((1 - rec) * len(scores_pos)))]), 3)


if args.presets:
    SIDECAR = args.out or SIDECAR
    side = json.load(open(SIDECAR, encoding="utf-8"))
    base = side["thresholds"]
    cols = {}   # target -> (scores, labels) on its calibration set
    for j, t in enumerate(TARGETS):
        if t in res and t in base:
            m = np.array([r.get(t) is not None for r in rows])
            cols[t] = (p[m, j], np.array([r[t] for r in rows if r.get(t) is not None], dtype=bool))
    if "t_nude" in cols and nude_cal == "nude_test(dev)":
        cols["t_nude"] = (ns, ny)
    presets, measured = {}, {}
    for name, rec in PRESET_RECALL.items():
        th = {}
        for t, (sc, y) in cols.items():
            if t not in rec or y.sum() < 20:
                continue
            v = at_recall(sc[y], rec[t])
            th[t] = min(v, base[t]) if name == "strict" else max(v, base[t])
        if "t_casual" in th:   # level 2's casual rule moves with t_casual, as calibrate --write sets it
            th["t_casual_at_l2"] = max(th["t_casual"], base.get("t_casual_at_l2", 0.7)) if name == "relaxed" \
                else min(base.get("t_casual_at_l2", 0.85), max(th["t_casual"], 0.7))
        presets[name] = th
    for name, th in [("balanced", base)] + list(presets.items()):
        row = {}
        for t, (sc, y) in cols.items():
            v = th.get(t, base[t])
            row[t] = dict(thr=v, tpr=round(float((sc[y] >= v).mean()), 3), fpr=round(float((sc[~y] >= v).mean()), 3))
        measured[name] = row
        print(f"{name:9s} " + " | ".join(f"{t} {d['thr']:.2f} TPR {d['tpr']:.0%} FPR {d['fpr']:.0%}" for t, d in row.items()))
    side["presets"] = presets
    side["presets_measured"] = dict(eval_part="dev", nude_cal=nude_cal, recall_targets=PRESET_RECALL, **measured)
    json.dump(side, open(SIDECAR, "w", newline="\n", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote presets to", SIDECAR)
    sys.exit(0)
if args.write or args.out:
    SIDECAR = args.out or SIDECAR
    keep = ("t_reveal", "t_casual", "t_woman", "t_manpart", "t_nude") + (("t_strong",) if has_strong else ())
    th = {k: v for k, v in best.items() if k in keep}
    th["t_casual_at_l2"] = max(th.get("t_casual", 0.5), 0.7)
    # Sure-nudity gate (tap to reveal, spec 2.3.4): not calibrated here; measure it per model with ml/nude_gate.py.
    th["t_nude_sure"] = 0.9
    th["t_nude_person"] = 0.5  # person gate on the nudity rule (user, 20 Dec 2026; FilterService.why)
    json.dump(dict(model=args.ckpt.replace("\\", "/").split("/")[-3 if "/out/" in args.ckpt else -2], ckpt=args.ckpt, eval_part="dev",
                   nude_cal=nude_cal, recall={k: RECALL[k] for k in keep}, thresholds=th), open(SIDECAR, "w", newline="\n"), indent=1)
    print("wrote", SIDECAR)
