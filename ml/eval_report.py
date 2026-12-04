"""Compare student checkpoints on the test set the way the app uses them (recall first).

    ml/.venv/Scripts/python ml/eval_report.py NAME=path/to/best.pt[@large] [...]

Per modesty level: y = "should be covered at this level", score = the max of the outputs that
cover at that level. Reports AUC and the false-cover rate (FPR) at 95% and 98% recall, plus the
current app rule (FilterService.THR_*) at level 2. Every run is appended to ml/out/progress.jsonl
and ml/out/progress.md, so improvements across rounds can be read in one table.
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS, feed_test  # noqa: E402
from exp0_eval import auc  # noqa: E402
from train_student import evaluate, load_net  # noqa: E402

APP = dict(reveal=0.4, casual_l2=0.7, nude=0.3)  # FilterService.kt


def fpr_at(score, y, recall):
    """Lowest FPR among thresholds that keep at least `recall` of the positives."""
    pos = np.sort(score[y])
    if len(pos) == 0:
        return float("nan"), float("nan")
    k = int(np.floor((1 - recall) * len(pos) + 1e-9))  # may miss k positives
    thr = pos[k]
    return float((score[~y] >= thr).mean()), float(thr)


def levels(p, rows):
    g = lambda t: np.array([np.nan if r.get(t) is None else r[t] for r in rows], float)  # noqa: E731
    P = {t: p[:, j] for j, t in enumerate(TARGETS)}
    return {
        "L1": (g("t_nude"), P["t_nude"]),
        "L2": (np.fmax(g("t_reveal"), g("t_nude")), np.maximum(P["t_reveal"], P["t_nude"])),
        "L3": (np.fmax(g("t_casual"), g("t_nude")), np.maximum.reduce([P["t_casual"], P["t_reveal"], P["t_nude"]])),
        "L4": (np.fmax(g("t_woman"), g("t_nude")), np.maximum.reduce([P["t_woman"], P["t_casual"], P["t_reveal"], P["t_nude"]])),
        "men": (g("t_manpart"), P["t_manpart"]),
        # v4: level 2 without "bare shoulders only" (NaN scores for 5-output models are skipped)
        "L2s": (np.fmax(g("t_strong"), g("t_nude")), np.maximum(P["t_strong"], P["t_nude"])),
    }, P


def report(name, ckpt, arch, rows):
    net = load_net(ckpt, arch)
    res, p = evaluate(net, rows)
    L, P = levels(p, rows)
    out = dict(time=time.strftime("%Y-%m-%d %H:%M"), name=name, ckpt=ckpt, n=len(rows))
    for k, (y, s) in L.items():
        m = ~np.isnan(y) & ~np.isnan(s)
        if not m.any():
            continue
        yb = y[m].astype(bool)
        f95, _ = fpr_at(s[m], yb, 0.95)
        f98, t98 = fpr_at(s[m], yb, 0.98)
        out[k] = dict(auc=round(auc(s[m], yb.astype(float)), 3), pos=int(yb.sum()), n=int(m.sum()),
                      fpr95=round(f95, 3), fpr98=round(f98, 3), thr98=round(t98, 3))
    y, _ = L["L2"]
    m = ~np.isnan(y)
    app = (P["t_reveal"] >= APP["reveal"]) | (P["t_casual"] >= APP["casual_l2"]) | (P["t_nude"] >= APP["nude"])
    yb = y[m].astype(bool)
    out["L2_app"] = dict(recall=round(float(app[m][yb].mean()), 3), fpr=round(float(app[m][~yb].mean()), 3))
    out["auc"] = {k: round(v, 3) for k, v in res.items()}
    # per test subset, level 2 AUC
    sub = {}
    for sname in ("feed", "feed2", "web_test", "commons"):
        idx = np.array([f"/{sname}/" in r["path"] for r in rows])
        mm = m & idx
        if mm.sum() and 0 < y[mm].sum() < mm.sum():
            sub[sname] = round(float(auc(L["L2"][1][mm], y[mm])), 3)
    out["L2_auc_by_set"] = sub
    return out


def main():
    rows = feed_test()
    os.makedirs("ml/out", exist_ok=True)
    md = "ml/out/progress.md"
    if not os.path.exists(md):
        with open(md, "w", encoding="utf-8", newline="\n") as f:
            f.write("| time | model | L1 AUC / FPR@98 | L2 AUC / FPR@95 / FPR@98 | L2 app rule recall / FPR | "
                    "L3 AUC / FPR@98 | L4 AUC | men AUC | L2 AUC by set |\n|---|---|---|---|---|---|---|---|---|\n")
    for a in sys.argv[1:]:
        name, spec = a.split("=", 1)
        ckpt, arch = (spec.split("@") + ["small"])[:2]
        o = report(name, ckpt, arch, rows)
        print(json.dumps(o))
        with open("ml/out/progress.jsonl", "a") as f:
            f.write(json.dumps(o) + "\n")
        with open(md, "a", encoding="utf-8", newline="\n") as f:
            f.write(f"| {o['time']} | {name} | {o['L1']['auc']} / {o['L1']['fpr98']:.0%} | "
                    f"{o['L2']['auc']} / {o['L2']['fpr95']:.0%} / {o['L2']['fpr98']:.0%} | "
                    f"{o['L2_app']['recall']:.0%} / {o['L2_app']['fpr']:.0%} | {o['L3']['auc']} / {o['L3']['fpr98']:.0%} | "
                    f"{o['L4']['auc']} | {o['men']['auc']} | {o['L2_auc_by_set']} |\n")


if __name__ == "__main__":
    main()
