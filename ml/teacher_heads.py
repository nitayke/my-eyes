"""Fit the big teacher's heads on the PC from embeddings computed on Kaggle (ml/kaggle_teacher).

The GPU only embeds images (SigLIP so400m); fitting the per-target heads is cheap, so it is done
here, where several variants can be compared on the full test set (feed + web + Commons +
nudity test) before any student is trained.

    ml/.venv/Scripts/python ml/teacher_heads.py ml/out/teacher_big2 eval      # compare variants
    ml/.venv/Scripts/python ml/teacher_heads.py ml/out/teacher_big2 write V   # soft labels with variant V

Lesson (3 Dec 2026): thousands of trusted "no person" negatives made the heads learn "is there a
person" instead of exposure (woman AUC 0.96 -> 0.86). Here those sources get a capped share of
the negative weight, and each head can be fit on people photos only.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS  # noqa: E402
from exp0_eval import auc  # noqa: E402

NOPEOPLE = ("oi_neg", "oi_big_neg")
VARIANTS = {  # name -> (share of negative weight for no-person sources, l2, hidden units or 0)
    "lin_raw": (None, 5.0, 0),     # the Kaggle recipe (no reweighting)
    "lin_cap10": (0.10, 5.0, 0),
    "lin_cap25": (0.25, 5.0, 0),
    "lin_cap10_l2x": (0.10, 50.0, 0),
    "mlp_cap10": (0.10, 5.0, 256),
}


def load(d):
    x = np.load(f"{d}/emb_big.npy").astype(np.float32)
    rows = json.load(open(f"{d}/rows_kept.json"))
    xt = np.load(f"{d}/emb_test.npy").astype(np.float32)
    test = json.load(open(f"{d}/test_rows.json"))
    assert len(rows) == len(x) and len(test) == len(xt)
    return rows, x, test, xt


def fit_head(x, y, w, l2, hidden, epochs=300):
    torch.manual_seed(0)
    X, Y, W = torch.tensor(x), torch.tensor(y, dtype=torch.float32), torch.tensor(w, dtype=torch.float32)
    W = W / W.mean()
    if hidden:
        m = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.GELU(), torch.nn.Dropout(0.2),
                                torch.nn.Linear(hidden, 1))
    else:
        m = torch.nn.Linear(x.shape[1], 1)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3 if hidden else 1e-2)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    n = len(Y)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for k in range(0, n, 4096):
            i = perm[k:k + 4096]
            m.train()
            z = m(X[i]).squeeze(1)
            loss = (bce(z, Y[i]) * W[i]).mean() + l2 / n * sum((p ** 2).sum() for p in m.parameters() if p.dim() > 1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if not hidden and ep >= 60:  # linear converges fast
            break
        if hidden and ep >= 40:
            break
    m.eval()
    return m


def weights(rows, idx, t, cap):
    w = np.ones(len(idx))
    if cap is None:
        return w
    src = np.array([rows[i]["src"] for i in idx])
    y = np.array([rows[i][t] for i in idx])
    nop = np.isin(src, NOPEOPLE) & (y == 0)
    other_neg = (~nop) & (y == 0)
    if nop.sum() and other_neg.sum():
        # no-person negatives together weigh `cap` of all negative weight
        w[nop] = cap / (1 - cap) * other_neg.sum() / nop.sum()
    pos, neg = y == 1, y == 0
    w[pos] *= w[neg].sum() / max(w[pos].sum(), 1)  # balance classes
    return w


def run(rows, x, test, xt, variant):
    cap, l2, hidden = VARIANTS[variant]
    mu, sd = x.mean(0), x.std(0) + 1e-6
    xs, xts = (x - mu) / sd, (xt - mu) / sd
    P, PT = {}, {}
    for t in TARGETS:
        idx = [i for i, r in enumerate(rows) if r[t] is not None]
        y = np.array([rows[i][t] for i in idx], float)
        m = fit_head(xs[idx], y, weights(rows, idx, t, cap), l2, hidden)
        with torch.no_grad():
            P[t] = torch.sigmoid(m(torch.tensor(xs)).squeeze(1)).numpy()
            PT[t] = torch.sigmoid(m(torch.tensor(xts)).squeeze(1)).numpy()
    return P, PT


def report(test, PT, name):
    sets = {"all": lambda p: True, "feed": lambda p: "/feed" in p, "web": lambda p: "/web_test/" in p,
            "nude_test": lambda p: "/nude_test/" in p}
    out = []
    for t in TARGETS:
        cells = []
        for sname, f in sets.items():
            m = np.array([r.get(t) is not None and f(r["path"]) for r in test])
            y = np.array([test[i][t] for i in np.where(m)[0]], float)
            a = auc(PT[t][m], y) if m.sum() and 0 < y.sum() < m.sum() else float("nan")
            cells.append(f"{sname} {a:.3f}")
        out.append(f"  {t:10s} " + " | ".join(cells))
    print(name + "\n" + "\n".join(out), flush=True)


def main():
    d, cmd = sys.argv[1], sys.argv[2]
    rows, x, test, xt = load(d)
    if cmd == "eval":
        for v in (sys.argv[3:] or VARIANTS):
            _, PT = run(rows, x, test, xt, v)
            report(test, PT, v)
    elif cmd == "write":
        v = sys.argv[3]
        P, PT = run(rows, x, test, xt, v)
        report(test, PT, v)
        for i, r in enumerate(rows):
            for t in TARGETS:
                r["soft_" + t] = round(float(P[t][i]), 4)
        json.dump(rows, open(f"{d}/soft_labels_v3.json", "w"))
        print("wrote", len(rows), "rows ->", f"{d}/soft_labels_v3.json")


if __name__ == "__main__":
    main()
