"""Is the student's gap to the teacher a fit problem (it cannot even copy the teacher on its own training
images) or a generalization problem (it copies on train but not on unseen images)?

Scores a sample of the training pool and the dev test sets with a student, and compares to the teacher's
label built the same way on both sides: per crop nudity = mean(ft3, ft7), other outputs = ft7, then
max(whole, 4 corner tiles) (the v8 label recipe, `label8.py`). Train side: the saved v8 soft labels.
Test side: the teachers' saved test scores (`ml/out/ft{3,7}/ft_scores_e5.json`).

    ml/.venv/Scripts/python ml/distill_gap.py ml/out/student_v7/out/best.pt@large [N_RANDOM=1500]
Writes ml/out/distill_gap_<name>.json (scores, resumable) and prints the report.
"""
import json
import os
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import feed_test, nude_test  # noqa: E402
from phone_eval import student  # noqa: E402

POOL = "ml/out/kaggle/v8_state/soft_labels_big.json"
OUT = [(0, "woman"), (2, "reveal"), (4, "nude")]


def auc(s, y):
    y = y.astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    r = np.empty(len(s))
    r[np.argsort(s)] = np.arange(1, len(s) + 1)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def test_teacher():
    f3 = json.load(open("ml/out/ft3/ft_scores_e5.json"))
    f7 = json.load(open("ml/out/ft7/ft_scores_e5.json"))
    out = {}
    for p in f7:
        if p not in f3:
            continue
        c7 = np.array([f7[p]["whole"]] + f7[p]["tiles"])[:, :5]
        c3 = np.array([f3[p]["whole"]] + f3[p]["tiles"])[:, :5]
        c = c7.copy()
        c[:, 4] = (c7[:, 4] + c3[:, 4]) / 2
        out[p] = c.max(0)
    return out


def main():
    spec = sys.argv[1]
    n_rand = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    name = os.path.basename(os.path.dirname(os.path.dirname(spec.split("@")[0]))) or "student"
    cache_p = f"ml/out/distill_gap_{name}.json"
    rng = random.Random(0)
    pool = [r for r in json.load(open(POOL)) if os.path.exists(r["path"])]
    hard = [r for r in pool if max(r.get("soft_t_reveal", 0), r.get("soft_t_nude", 0)) > 0.5]
    nud = [r for r in pool if r["src"] in ("commons", "commons2")]
    train = {}
    for tag, rows, n in (("random", pool, n_rand), ("boundary", hard, 1000), ("commons", nud, 1000)):
        for r in rng.sample(rows, min(n, len(rows))):
            train.setdefault(r["path"], (tag, [r.get(f"soft_t_{k}") for _, k in OUT]))
    tt = test_teacher()
    test = {}
    for tag, rows in (("nude_test", nude_test(part="dev")), ("feed_test", feed_test(part="dev"))):
        for r in rows:
            if r["path"] in tt:
                test[r["path"]] = (tag, [float(tt[r["path"]][j]) for j, _ in OUT],
                                   [r.get(f"t_{k}") for _, k in OUT])
    cache = json.load(open(cache_p)) if os.path.exists(cache_p) else {}
    f = student(spec)
    todo = [p for p in list(train) + list(test) if p not in cache]
    print(f"train {len(train)} test {len(test)} to score {len(todo)}", flush=True)
    for k, p in enumerate(todo):
        cache[p] = f(Image.open(p).convert("RGB"))[:5]
        if k % 250 == 0:
            print("scored", k, "/", len(todo), flush=True)
            json.dump(cache, open(cache_p, "w"))
    json.dump(cache, open(cache_p, "w"))

    def block(label, items, truth=False):
        print(f"\n{label} (n={len(items)})")
        for i, (j, k) in enumerate(OUT):
            t = np.array([v[1][i] if v[1][i] is not None else np.nan for _, v in items], float)
            s = np.array([cache[p][j] for p, _ in items], float)
            m = ~np.isnan(t)
            t, s = t[m], s[m]
            line = (f"  {k:6s} MAE {np.abs(s - t).mean():.3f} | |err|>0.3 {(np.abs(s - t) > 0.3).mean():5.1%} "
                    f"| agree AUC (teacher>0.5) {auc(s, t > 0.5):.3f} ({int((t > 0.5).sum())} pos)")
            if truth:
                y = np.array([v[2][i] if v[2][i] is not None else np.nan for _, v in items], float)[m]
                g = ~np.isnan(y)
                line += f" | true-label AUC teacher {auc(t[g], y[g]):.3f} student {auc(s[g], y[g]):.3f}"
            print(line)

    for tag in ("random", "boundary", "commons"):
        block(f"TRAIN {tag}", [(p, v) for p, v in train.items() if v[0] == tag])
    for tag in ("nude_test", "feed_test"):
        block(f"TEST {tag} dev", [(p, v) for p, v in test.items() if v[0] == tag], truth=True)


if __name__ == "__main__":
    main()
