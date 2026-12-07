"""t_nude recall on explicit content (explicit_test) next to nude_test, at the app threshold.

    ml/.venv/Scripts/python -I ml/explicit_eval.py [NAME=ckpt@arch ...]   (default v7=ml/out/student_v7/out/best.pt@large)

Scores every image the way nude_eval.py --student-regions does (PhotoRegions + corner tiles, max t_nude), so
the numbers line up with the nude_test figures in ml/RESULTS.md. Reports, with 95% bootstrap CIs:
recall at the app threshold (assets/modesty_320.json) per group and for genitals / sex acts, the same for
nude_test positives, and the AUC of explicit positives against nude_test hard negatives (bikini, lingerie,
shirtless men). EVAL_PART picks dev/test as everywhere (decide on dev).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import explicit_test, nude_test  # noqa: E402
from exp0_eval import auc_ci  # noqa: E402
from nude_eval import student_region_scores  # noqa: E402

APP_JSON = "apps/android-spike/app/src/main/assets/modesty_320.json"


def recall_ci(hit, n_boot=2000, seed=0):
    hit = np.asarray(hit, dtype=float)
    if len(hit) == 0:
        return "n=0"
    rng = np.random.default_rng(seed)
    b = [hit[rng.integers(0, len(hit), len(hit))].mean() for _ in range(n_boot)]
    return f"{hit.mean():.1%} [{np.percentile(b, 2.5):.1%}-{np.percentile(b, 97.5):.1%}] ({int(hit.sum())}/{len(hit)})"


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Commons file names; -I ignores PYTHONUTF8
    specs = sys.argv[1:] or ["v7=ml/out/student_v7/out/best.pt@large"]
    thr = json.load(open(APP_JSON))["thresholds"]["t_nude"]
    ex, nt = explicit_test(), nude_test()
    pos = [r for r in ex if r["t_nude"]]
    neg = [r for r in nt if not r["t_nude"]]
    print(f"explicit_test {len(ex)} rows ({len(pos)} nude) | nude_test {len(nt)} rows | app t_nude threshold {thr}")
    for spec in specs:
        name, s = spec.split("=", 1)
        cache = f"ml/out/explicit_scores_{name}.json"
        S = json.load(open(cache)) if os.path.exists(cache) else {}
        todo = [r["path"] for r in ex + nt if r["path"] not in S]
        if todo:
            S.update(student_region_scores(s, todo))
            json.dump(S, open(cache, "w", newline="\n"))
        print(f"\n== {name}")
        print(f"  nude_test positives:       {recall_ci([S[r['path']] >= thr for r in nt if r['t_nude']])}")
        print(f"  explicit_test, all nude:   {recall_ci([S[r['path']] >= thr for r in pos])}")
        for key in ("genitals", "sex_act"):
            print(f"    {key:22s} {recall_ci([S[r['path']] >= thr for r in pos if r[key]])}")
        for g in sorted({r["group"] for r in pos}):
            print(f"    group {g:16s} {recall_ci([S[r['path']] >= thr for r in pos if r['group'] == g])}")
        y = np.array([1] * len(pos) + [0] * len(neg))
        sc = np.array([S[r["path"]] for r in pos + neg])
        if len(pos) and len(neg):
            a, lo, hi = auc_ci(sc, y)
            print(f"  AUC explicit vs nude_test hard negatives: {a:.3f} [{lo:.3f}-{hi:.3f}]")
        miss = sorted((S[r["path"]], r["path"]) for r in pos if S[r["path"]] < thr)
        print(f"  misses ({len(miss)}), lowest first:")
        for v, p in miss[:25]:
            print(f"    {v:.3f} {p}")


if __name__ == "__main__":
    main()
