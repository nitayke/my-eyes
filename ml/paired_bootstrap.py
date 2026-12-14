"""Paired bootstrap of two student checkpoints on the same dev rows (same resampled images for both).

    ml/.venv/Scripts/python -I ml/paired_bootstrap.py NAME_A=ckpt_a[@large] NAME_B=ckpt_b[@large] [N=2000] [SET=nude]
SET=feed (default): feed_test dev, all levels. SET=nude: nude_test dev (held-out Commons nudity + hard negatives), L1.
SET=nudeall: nude_test + explicit_test dev (262 nudity positives), L1.
Reports, per level, the 95% interval of metric(B) - metric(A) for AUC and FPR@95 / FPR@98 recall.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import explicit_test, feed_test, nude_test  # noqa: E402
from eval_report import fpr_at, levels  # noqa: E402
from exp0_eval import auc  # noqa: E402
import train_student  # noqa: E402
from train_student import evaluate, load_net  # noqa: E402

args = [a for a in sys.argv[1:] if "=" in a]
N = 2000
SET = "feed"
models = []
for a in args:
    k, v = a.split("=", 1)
    if k == "N":
        N = int(v)
    elif k == "SET":
        SET = v
    else:
        models.append((k, v))
rows = {"nude": nude_test, "nudeall": lambda: nude_test() + explicit_test()}.get(SET, feed_test)()
scores = {}
for name, ck in models:
    ckpt, *opt = ck.split("@")  # ckpt[@large|@medium...][@256]: arch and an input size other than 320
    arch = next((o for o in opt if not o.isdigit()), "small")
    train_student.SIZE = next((int(o) for o in opt if o.isdigit()), 320)
    _, p = evaluate(load_net(ckpt, arch), rows)
    scores[name] = levels(p, rows)[0]
(an, _), (bn, _) = models
rng = np.random.default_rng(0)
for lv in ("L1", "L2", "L3", "L4"):
    y, sa = scores[an][lv]
    _, sb = scores[bn][lv]
    m = ~np.isnan(y) & ~np.isnan(sa) & ~np.isnan(sb)
    if not m.any():
        continue
    y, sa, sb = y[m].astype(bool), sa[m], sb[m]
    idx = np.arange(len(y))
    d = {"auc": [], "fpr95": [], "fpr98": []}
    for _ in range(N):
        b = rng.choice(idx, len(idx), replace=True)
        yy = y[b]
        if yy.sum() < 5 or (~yy).sum() < 5:
            continue
        d["auc"].append(auc(sb[b], yy.astype(float)) - auc(sa[b], yy.astype(float)))
        d["fpr95"].append(fpr_at(sb[b], yy, 0.95)[0] - fpr_at(sa[b], yy, 0.95)[0])
        d["fpr98"].append(fpr_at(sb[b], yy, 0.98)[0] - fpr_at(sa[b], yy, 0.98)[0])
    out = [f"{lv} (pos {int(y.sum())}, n {len(y)}) {bn}-{an}:"]
    for k, v in d.items():
        v = np.array(v)
        lo, hi = np.percentile(v, [2.5, 97.5])
        pt = {"auc": auc(sb, y.astype(float)) - auc(sa, y.astype(float)),
              "fpr95": fpr_at(sb, y, .95)[0] - fpr_at(sa, y, .95)[0],
              "fpr98": fpr_at(sb, y, .98)[0] - fpr_at(sa, y, .98)[0]}[k]
        out.append(f"{k} {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]{'' if lo <= 0 <= hi else ' *'}")
    print("  ".join(out), flush=True)
