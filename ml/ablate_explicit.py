"""Fast loop for ext_explicit_train: SigLIP-base teacher heads with vs without the male close-up pool.

    ml/.venv/Scripts/python -I ml/ablate_explicit.py

Scores whole images (no PhotoRegions) on the dev part: t_nude AUC of explicit_test positives (all, and the
male_genitals group) against nude_test hard negatives, nude_test AUC, false covers at 95/98% recall on
nude_test + explicit positives, and recall of explicit positives at the threshold that gives 98% recall on
nude_test positives (how the app threshold is chosen). Decide on dev; CIs from exp0_eval.auc_ci.
Training rows not yet in the embedding cache are left out (as in ablate.py); new test/pool images are embedded.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablate import fpr_at  # noqa: E402
from dataset import build, explicit_test, nude_test  # noqa: E402
from exp0_eval import auc_ci  # noqa: E402
from teacher import embed, fit, load_cache, predict  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cache = load_cache()  # like ablate.py: only rows already embedded (embedding all of build() takes hours on the PC)
    rows = [r for r in build() if r["path"] in cache]
    ex, nt = explicit_test(), nude_test()
    xr = np.stack([cache[r["path"]] for r in rows])
    pos = [r for r in ex if r["t_nude"]]
    neg = [r for r in nt if not r["t_nude"]]
    ntp = [r for r in nt if r["t_nude"]]
    xe, xn, xp = (embed([r["path"] for r in s]) for s in (pos, neg, ntp))
    new = np.array([r["src"] == "explicit_train" for r in rows])
    print(f"train rows {len(rows)} (explicit_train {new.sum()}) | dev: explicit nude {len(pos)}, "
          f"nude_test pos {len(ntp)} / neg {len(neg)}")
    male = np.array([r["group"] == "male_genitals" for r in pos])
    for name, keep in (("without", ~new), ("with", np.ones(len(rows), bool))):
        heads = fit([r for r, k in zip(rows, keep) if k], xr[keep])
        se, sn, sp = (predict(heads, x)["t_nude"] for x in (xe, xn, xp))
        cells = []
        for lab, s in (("explicit", se), ("male", se[male]), ("nude_test", sp)):
            a, lo, hi = auc_ci(np.r_[s, sn], np.r_[np.ones(len(s)), np.zeros(len(sn))], n=500)
            cells.append(f"{lab} AUC {a:.3f} [{lo:.3f}-{hi:.3f}]")
        thr = np.sort(sp)[int(np.floor(0.02 * len(sp)))]
        allpos = np.r_[sp, se]
        y = np.r_[np.ones(len(allpos), bool), np.zeros(len(sn), bool)]
        sc = np.r_[allpos, sn]
        print(f"{name:8s} " + " | ".join(cells))
        print(f"         at 98% nude_test recall: explicit recall {np.mean(se >= thr):.1%}, male {np.mean(se[male] >= thr):.1%}, "
              f"false covers {np.mean(sn >= thr):.0%} | all pos fp@95 {fpr_at(sc, y, .95):.0%} fp@98 {fpr_at(sc, y, .98):.0%}",
              flush=True)


if __name__ == "__main__":
    main()
