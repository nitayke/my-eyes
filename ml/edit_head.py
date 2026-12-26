"""A small correction of a phone model's last layer: pictures of a kind that must never be covered (emojis) get low answers, and what it says about real pictures stays as it was (27 Dec 2026). No training: ridge
regression on the features of ml/head_feats.py, both views; the change of every output is pulled to 0 on the phone regions and labeled pictures of the training pool (never the locked test).

    ml/.venv/Scripts/python ml/edit_head.py SRC.pt DST.pt FEATS --down emofit --test emotest --keep phone,hard,audit [--lam 30] [--low -6]      # also writes the locked scores of DST, both views

It prints the answers on the emojis that it did not see, and how much the answers on real pictures move (fitted on four fifths of them, measured on the last fifth)."""
import argparse
import json
import os

import numpy as np
import torch

from refit_head import hidden

OUT = dict(casual=1, reveal=2, nude=4, strong=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("feats")
    ap.add_argument("--down", default="emofit")
    ap.add_argument("--test", default="emotest")
    ap.add_argument("--keep", default="phone,hard,audit")
    ap.add_argument("--lam", type=float, default=30.0, help="how strongly the change itself is held small")
    ap.add_argument("--low", type=float, default=-6.0, help="log-odds that the pictures of --down should not exceed")
    ap.add_argument("--down-x", type=float, default=1.0, help="weight of one of them against a real picture")
    a = ap.parse_args()
    sd = torch.load(a.src, map_location="cpu")
    net = sd.get("model", sd)
    w, b0 = net["head.3.weight"], net["head.3.bias"]
    both = lambda n: np.concatenate([hidden(np.load(f"{a.feats}/{n}{v}.npz")["h"], net) for v in ("", "_inner12")]).astype(np.float32)  # noqa: E731
    down, test, keep = both(a.down), both(a.test), np.concatenate([both(n) for n in a.keep.split(",")])
    mu, sigma = keep.mean(0), keep.std(0).clip(1e-2)
    mu, sigma = mu.astype(np.float32), sigma.astype(np.float32)
    add = lambda x: np.concatenate([(x - mu) / sigma, np.ones((len(x), 1), np.float32)], 1)  # noqa: E731
    D, T = add(down).astype(np.float64), add(test).astype(np.float64)
    part = np.random.default_rng(1).permutation(len(keep)) % 5 == 0
    square = lambda x: sum(c.T @ c for c in (add(x[q:q + 4096]).astype(np.float64) for q in range(0, len(x), 4096)))  # noqa: E731  (a few MB at a time: this PC has little memory)
    some, rest = square(keep[~part]), square(keep[part])
    K = add(keep[part])
    raw = lambda x, k: x @ w[k].double().numpy() + float(b0[k])  # noqa: E731

    def solve(k, use):
        want = np.minimum(raw(down, k), a.low) - raw(down, k)
        A = a.down_x * D.T @ D + use + a.lam * np.diag([1.0] * (D.shape[1] - 1) + [0.0])
        return np.linalg.solve(A, a.down_x * D.T @ want)

    p = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    for name, k in OUT.items():
        d = solve(k, some)
        z, z1, move = raw(test, k), raw(test, k) + T @ d, K @ d
        real = raw(keep[part], k)
        hot = real > -3
        print(f"{name:7s} emojis not seen: over .05 {np.mean(p(z) > .05):6.2%} -> {np.mean(p(z1) > .05):6.2%}, over .2 {np.mean(p(z) > .2):6.2%} -> {np.mean(p(z1) > .2):6.2%}"
              f" | real pictures move by {np.sqrt(np.mean(move ** 2)):.3f} log-odds (those over .05: mean {move[hot].mean():+.3f}, spread {move[hot].std():.3f}, lowest percent {np.quantile(move[hot], .01):+.2f})")
        d = solve(k, some + rest)
        w[k] += torch.tensor(d[:-1] / sigma, dtype=w.dtype)
        b0[k] += float(d[-1] - (mu / sigma * d[:-1]).sum())
    torch.save(sd, a.dst)
    print("written:", a.dst)
    from locked_test import MANIFEST
    sha, name = {r["path"]: r["sha1"] for r in map(json.loads, open(MANIFEST, encoding="utf-8"))}, os.path.splitext(os.path.basename(a.dst))[0]
    for src, dst in (("locked", f"ml/out/locked_v7_scores_{name}.json"), ("locked_inner12", f"ml/out/locked_v7_inner12_{name}.json")):
        f = np.load(f"{a.feats}/{src}.npz")
        q = p((hidden(f["h"], net) @ w.float().numpy().T + b0.float().numpy()).astype(float))
        json.dump({sha[str(s)]: [round(float(v), 6) for v in r[:6]] for s, r in zip(f["paths"], q) if str(s) in sha}, open(dst, "w", encoding="utf-8", newline="\n"))


if __name__ == "__main__":
    main()
