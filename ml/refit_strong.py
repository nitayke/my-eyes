"""Level 2 by guide v10 without a training: only the row of `strong` in the phone model's last layer is fitted again; features and the other 14 outputs stay as they are (ml/RESULTS.md, 30 Dec 2026).

    python ml/refit_strong.py f34m.pt feats_f34m WORK OUT.pt [--lam .003]

WORK: f.npz (6,000 women pictures of the f36 packs: the three teachers' pooled features and logits), stu.npz (the phone model's features of the same pictures, `h`), teacher_heads_v10.npz.
Target = the highest of the teachers' swimwear, breast skin, "most of the belly" and "thigh to the hip" (as train_long.py --strong-heads). Rows of phone.npz / hard.npz where the model says a clear no hold it down:
their target is its own old answer, and together they weigh as much as the pictures. No row of the locked test takes part. The bars have to be set again afterwards.
"""
import argparse
import json
import os

import numpy as np
import torch

G, SWIM, BREAST = 5, 6, 7
WEIGHTS = {"ft19x6_lp1v9_raw": .4, "ft20": .3, "lp2v9": .3}


def main(a):
    sd = torch.load(a.ckpt, map_location="cpu")
    d = {k: v.float().numpy() for k, v in sd.items() if k.startswith("head.")}

    def hidden(h):
        h = h.astype("f4") @ d["head.0.weight"].T + d["head.0.bias"]
        return h * np.clip(h + 3, 0, 6) / 6
    old = lambda q: q @ d["head.3.weight"][G] + d["head.3.bias"][G]  # noqa: E731
    f, s, q = (np.load(f"{a.work}/{n}.npz") for n in ("f", "stu", "teacher_heads_v10"))
    assert (f["f"] == s["f"]).all()
    z = sum(w * np.clip(f[f"z_{t}"], -7.6, 7.6) for t, w in WEIGHTS.items())

    def ask(k):
        p = sum((f[t] / np.linalg.norm(f[t], axis=1, keepdims=True) * float(q["scale"])) @ q[f"{k}_{t}_w"] + q[f"{k}_{t}_b"] for t in WEIGHTS) / len(WEIGHTS)
        return q[f"{k}_cal"][0] * p + q[f"{k}_cal"][1]
    goal = np.clip(np.max([z[:, SWIM], z[:, BREAST], ask("belly"), ask("thigh")], 0), -7.6, 7.6)
    test = {json.loads(v)["path"] for v in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "locked_test_v13.jsonl"), encoding="utf-8")}
    calm = []
    for n in ("phone", "hard"):
        v = np.load(f"{a.feats}/{n}.npz")
        calm.append(hidden(v["h"][(v["z"][:, G] < -3) & np.array([str(p).replace("\\", "/") not in test for p in v["paths"]])]))
    calm, x = np.concatenate(calm), hidden(s["h"])
    n, x = len(x), np.concatenate([x, calm])
    x, y = torch.tensor(x), torch.sigmoid(torch.tensor(np.r_[goal, old(calm)], dtype=torch.float32))
    o, weight = torch.tensor(old(x.numpy())), torch.ones(len(x))
    weight[n:] = n / len(calm)
    mu, dev = x.mean(0), x.std(0) + .05
    u, w, b, k = (x - mu) / dev, torch.zeros(x.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True), torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b, k], max_iter=200, line_search_fn="strong_wolfe")

    def step():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(k * o + u @ w + b, y, weight=weight) + a.lam * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(step)
    row = (w / dev).detach()
    W, B = sd["head.3.weight"].clone(), sd["head.3.bias"].clone()
    W[G] = (k.detach() * W[G].float() + row).to(W.dtype)
    B[G] = (k.detach() * B[G].float() + b.detach() - mu @ row).to(B.dtype)
    torch.save({**sd, "head.3.weight": W, "head.3.bias": B}, a.out)
    print(f"{n} pictures, {len(calm)} calm rows; scale of the old answer {float(k.detach()):.2f}; written: {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for v in ("ckpt", "feats", "work", "out"):
        ap.add_argument(v)
    ap.add_argument("--lam", type=float, default=.003)
    main(ap.parse_args())
