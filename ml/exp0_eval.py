"""Stage 0 evaluation: how well do SigLIP scores separate the crops the user labeled?

Reads ml/out/exp0/labels.json (from label.html) and the results/embeddings written by
exp0_zero_shot.py.

Labels per photo region are the agreed classes (docs/ml-modesty-plan.md section 4):
{"women": none|modest|casual|revealing|nude, "men": none|dressed|partial|nude} or {"skip": 1}.
For every filter threshold ("women >= revealing" = level 2, etc.) it reports ROC AUC of
  - zero-shot: P(class >= k) from the class prompts;
  - linear probe: leave-one-out logistic regression on the image embeddings (what a small
    trained head would do with a handful of labels).
Older binary labels ("modest"/"revealing" strings on body crops) are still evaluated.
AUC 0.5 = coin flip, 1.0 = perfect ranking. With ~60 images this is a direction, not a measurement.

    ml/.venv/Scripts/python ml/exp0_eval.py
"""
import argparse
import json
import os

import numpy as np

WOMEN = ["none", "modest", "casual", "revealing", "nude"]
MEN = ["none", "dressed", "partial", "nude"]
LEVEL = {"casual": "level 3", "revealing": "level 2", "nude": "level 1", "modest": "level 4"}


def auc(scores, y):
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return wins / (len(pos) * len(neg))


def auc_ci(s, y, n=1000, seed=0):
    """AUC with a 95% bootstrap interval: (auc, lo, hi). Differences inside the interval are noise."""
    import numpy as np
    s, y = np.asarray(s, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    a = auc(s, y)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            bs.append(auc(s[i], y[i]))
    return a, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def logreg_fast(x, y, l2=1.0, w_sample=None):
    """Same objective as logreg (mean BCE + l2/(2n)|w|^2), solved with L-BFGS: seconds, not minutes."""
    import torch
    X = torch.tensor(np.asarray(x), dtype=torch.float32)
    Y = torch.tensor(np.asarray(y), dtype=torch.float32)
    S = torch.ones(len(Y)) if w_sample is None else torch.tensor(np.asarray(w_sample), dtype=torch.float32)
    S = S / S.mean()
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=200, line_search_fn="strong_wolfe")
    n = len(Y)

    def closure():
        opt.zero_grad()
        z = X @ w + b
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, Y, reduction="none") * S).mean()             + l2 / (2 * n) * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy().astype(np.float64), float(b)


def logreg(x, y, l2=1.0, iters=500, lr=0.5):
    w = np.zeros(x.shape[1])
    b = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(x @ w + b)))
        g = p - y
        w -= lr * (x.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return w, b


def loo_probe(x, y):
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    out = np.zeros(len(y))
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        w, b = logreg(x[m], y[m])
        out[i] = x[i] @ w + b
    return out


def report(name, y, zero, emb):
    n_pos = int(y.sum())
    if n_pos < 2 or len(y) - n_pos < 2:
        print(f"  {name:32s} pos={n_pos:2d} neg={len(y) - n_pos:2d}  (too few to measure)")
        return
    probe = loo_probe(emb, y)
    print(f"  {name:32s} pos={n_pos:2d} neg={len(y) - n_pos:2d}  zero-shot AUC {auc(zero, y):.2f}"
          f"  probe AUC {auc(probe, y):.2f}")


def eval_regions(results, emb, labels):
    idx = [i for i, r in enumerate(results)
           if r["kind"] == "region" and isinstance(labels.get(r["id"]), dict)
           and "women" in labels[r["id"]] and "men" in labels[r["id"]] and not labels[r["id"]].get("skip")]
    if not idx:
        return
    w = np.array([WOMEN.index(labels[results[i]["id"]]["women"]) for i in idx])
    m = np.array([MEN.index(labels[results[i]["id"]]["men"]) for i in idx])
    print(f"\n== regions: {len(idx)} labeled ==")
    print("  women:", {c: int((w == k).sum()) for k, c in enumerate(WOMEN)})
    print("  men:  ", {c: int((m == k).sum()) for k, c in enumerate(MEN)})
    for k in range(1, len(WOMEN)):
        zero = np.array([results[i]["ge"]["women"][k - 1] for i in idx])
        report(f"women >= {WOMEN[k]} ({LEVEL[WOMEN[k]]})", (w >= k).astype(float), zero, emb[idx])
    for k in range(1, len(MEN)):
        zero = np.array([results[i]["ge"]["men"][k - 1] for i in idx])
        report(f"men >= {MEN[k]}", (m >= k).astype(float), zero, emb[idx])


def eval_binary(results, emb, labels):
    for kind in ("body", "person"):
        idx = [i for i, r in enumerate(results)
               if r["kind"] == kind and labels.get(r["id"]) in ("modest", "revealing")]
        if not idx:
            continue
        y = np.array([labels[results[i]["id"]] == "revealing" for i in idx], dtype=float)
        print(f"\n== {kind} crops (binary labels): {len(idx)} labeled ==")
        report("overall revealing", y, np.array([results[i]["revealing"] for i in idx]), emb[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="ml/out/exp0")
    ap.add_argument("--labels", default=None, help="default: <root>/labels.json")
    ap.add_argument("--model", default="siglip-base-patch16-224")
    args = ap.parse_args()
    labels = json.load(open(args.labels or os.path.join(args.root, "labels.json"), encoding="utf-8"))
    d = os.path.join(args.root, args.model)
    results = json.load(open(os.path.join(d, "results.json")))
    emb = np.load(os.path.join(d, "embeddings.npy"))
    eval_binary(results, emb, labels)
    eval_regions(results, emb, labels)


if __name__ == "__main__":
    main()
