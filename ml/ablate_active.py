"""Fast loop for label-in-place batches (pick_active.py): base teacher heads with vs without one
active dir's Gemini labels. ablate.py cannot do this by path prefix, because these labels land on
the SOURCE images.

    ml/.venv/Scripts/python ml/ablate_active.py ml/data/active5

Reports, with paired bootstrap CIs (same test rows, resampled together):
  - L1: t_nude AUC on nude_test, false covers per hard-negative group at 98% recall;
  - L2: t_reveal AUC on feed_test (feed + web, no Commons), "annoying" covers at 95/98% recall
    (no woman or modest woman covered);
  - men: t_manpart AUC on feed_test.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset  # noqa: E402
from dataset import TARGETS, feed_test, nude_test  # noqa: E402
from exp0_eval import auc  # noqa: E402
from teacher import embed, fit, load_cache, predict  # noqa: E402


def heads_for(active_dirs, cache):
    dataset.ACTIVE_DIRS = active_dirs
    rows = [r for r in dataset.build() if r["path"] in cache]
    return fit(rows, np.stack([cache[r["path"]] for r in rows])), rows


def paired(sa, sb, y, f, n=1000):
    rng = np.random.default_rng(0)
    a, b = f(sa, y), f(sb, y)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            d.append(f(sb[i], y[i]) - f(sa[i], y[i]))
    return a, b, np.percentile(d, 2.5), np.percentile(d, 97.5)


def fc_at(s, y, rec, mask):
    thr = np.quantile(s[y == 1], 1 - rec)
    return float(np.mean(s[mask] >= thr))


def main(target):
    full = dataset.ACTIVE_DIRS
    without = tuple(d for d in full if os.path.normpath(d) != os.path.normpath(target))
    nt = nude_test()
    ft = [r for r in feed_test() if "/commons/" not in r["path"]]
    embed([r["path"] for r in nt + ft])
    cache = load_cache()
    out = {}
    for name, dirs in (("without", without), ("with", full)):
        h, rows = heads_for(dirs, cache)
        print(f"{name}: {len(rows)} rows, trusted t_nude=0: {sum(1 for r in rows if r['trusted'] and r['t_nude'] == 0)}")
        out[name] = (predict(h, np.stack([cache[r['path']] for r in nt])),
                     predict(h, np.stack([cache[r['path']] for r in ft])))
    # L1 on nude_test
    y = np.array([r["t_nude"] for r in nt], float)
    g = np.array([r["group"] for r in nt])
    sa, sb = out["without"][0]["t_nude"], out["with"][0]["t_nude"]
    a, b, lo, hi = paired(sa, sb, y, auc)
    print(f"\nL1 nude_test AUC {a:.3f} -> {b:.3f}  gain CI [{lo:+.3f}, {hi:+.3f}]")
    for rec in (0.95, 0.98):
        for grp in ("bikini", "lingerie", "shirtless_men"):
            print(f"  recall {rec:.0%} false covers {grp:13s} {fc_at(sa, y, rec, g == grp):.0%} -> {fc_at(sb, y, rec, g == grp):.0%}")
    # L2 / men on feed_test
    for t, label in (("t_reveal", "L2"), ("t_manpart", "men")):
        keep = [i for i, r in enumerate(ft) if r[t] is not None]
        yy = np.array([ft[i][t] for i in keep], float)
        sa, sb = out["without"][1][t][keep], out["with"][1][t][keep]
        a, b, lo, hi = paired(sa, sb, yy, auc)
        print(f"{label} feed+web AUC {a:.3f} -> {b:.3f}  gain CI [{lo:+.3f}, {hi:+.3f}]  (pos {int(yy.sum())})")
        if t == "t_reveal":
            ann = np.array([ft[i]["t_casual"] == 0 for i in keep])
            for rec in (0.95, 0.98):
                print(f"  annoying covers at {rec:.0%}: {fc_at(sa, yy, rec, ann):.0%} -> {fc_at(sb, yy, rec, ann):.0%}")


if __name__ == "__main__":
    main(sys.argv[1])
