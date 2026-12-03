"""Find training labels the teacher strongly disagrees with (out-of-fold), per source.

5-fold: each row is scored by heads fit WITHOUT it (SigLIP-base, ml/teacher.py recipe). A label is
suspicious when y=1 and p<LO or y=0 and p>HI. Prints counts per source/target and writes the
suspicious public images to ml/out/suspicious.txt (one path per line) for Gemini re-labeling.
Also the fast-loop check: does DROPPING the suspicious labels move test AUC (ml/ablate.py style)?

    ml/.venv/Scripts/python ml/label_clean.py
"""
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS, build, feed_test, nude_test  # noqa: E402
from exp0_eval import auc_ci  # noqa: E402
from teacher import fit, load_cache, predict  # noqa: E402

LO, HI = 0.05, 0.95


def main():
    cache = load_cache()
    rows = [r for r in build() if r["path"] in cache]
    x = np.stack([cache[r["path"]] for r in rows])
    fold = np.array([hash(r["path"]) % 5 for r in rows])
    oof = {t: np.zeros(len(rows)) for t in TARGETS}
    for k in range(5):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        p = predict(fit([rows[i] for i in tr], x[tr]), x[te])
        for t in TARGETS:
            oof[t][te] = p[t]
    sus = set()
    cnt = Counter()
    for t in TARGETS:
        for i, r in enumerate(rows):
            y = r[t]
            if y is None:
                continue
            if (y == 1 and oof[t][i] < LO) or (y == 0 and oof[t][i] > HI):
                cnt[(r.get("src", "?"), t, y)] += 1
                sus.add(i)
    tot = Counter(r.get("src", "?") for r in rows)
    print("suspicious rows", len(sus), "of", len(rows))
    for (s, t, y), n in sorted(cnt.items(), key=lambda kv: -kv[1])[:25]:
        print(f"  {s:12s} {t:10s} y={y}  {n:5d}  ({n / tot[s]:.1%} of {s})")
    with open("ml/out/suspicious.txt", "w", encoding="utf-8", newline="\n") as f:
        for i in sorted(sus):
            f.write(rows[i]["path"] + "\n")
    # fast loop: drop suspicious labels (set to None) and refit
    test = [r for r in feed_test() + nude_test() if r["path"] in cache]
    xt = np.stack([cache[r["path"]] for r in test])
    for name, rr in (("all labels", rows), ("drop suspicious", [
            {**r, **{t: None for t in TARGETS}} if i in sus and r.get("src") != "gemini" else r
            for i, r in enumerate(rows)])):
        p = predict(fit(rr, x), xt)
        cells = []
        for t in TARGETS:
            m = np.array([r.get(t) is not None for r in test])
            y = np.array([r[t] for r in test if r.get(t) is not None], float)
            a, lo, hi = auc_ci(p[t][m], y, n=200)
            cells.append(f"{t[2:]} {a:.3f} [{lo:.2f}-{hi:.2f}]")
        print(f"{name:16s} " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
