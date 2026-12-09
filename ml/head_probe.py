"""Is a student's nudity weakness in its head (pooling) or in its backbone features?

Takes the backbone feature map of each student (before any pooling), pools it two ways (mean only, as v8's timm
head; mean + max, as the torchvision students' head), trains a logistic probe for t_nude on training rows
(nude positives vs hard negatives: revealing / swimwear / shirtless, t_nude = 0) and scores nude_test dev.
If mean+max lifts v8 to v7's level, the head is to blame; if not, the features are.

    ml/.venv/Scripts/python ml/head_probe.py v7=ml/out/student_v7/out/best.pt@large v8=ml/out/student_v8/out/best.pt
Features are cached in ml/out/head_probe_<name>.npz.
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import build, nude_test  # noqa: E402
from exp0_eval import auc_ci  # noqa: E402

MAX_NEG = 4000


def pick_train():
    rows = [r for r in build() if r.get("t_nude") is not None and os.path.exists(r["path"])]
    pos = [r for r in rows if r["t_nude"] == 1]
    hard = [r for r in rows if r["t_nude"] == 0 and (r.get("t_reveal") == 1 or r.get("t_strong") == 1 or r.get("t_manpart") == 1)]
    random.Random(0).shuffle(hard)
    hard = hard[:MAX_NEG]
    return [r["path"] for r in pos + hard], np.array([1] * len(pos) + [0] * len(hard))


def features(spec, paths, cache):
    if os.path.exists(cache):
        z = np.load(cache)
        if list(z["paths"]) == paths:
            return z["mean"], z["max"]
    import torch
    from PIL import Image
    from train_student import DEV, letterbox, load_net, to_tensor
    ckpt, arch = spec.split("@") if "@" in spec else (spec, "small")
    net = load_net(ckpt, arch).to(DEV).eval()
    mean, mx = [], []
    with torch.no_grad():
        for k in range(0, len(paths), 32):
            x = torch.stack([to_tensor(letterbox(Image.open(p).convert("RGB"))) for p in paths[k:k + 32]]).to(DEV)
            xn = (x - net.mean) / net.std
            f = net.backbone.forward_features(xn) if net.backbone is not None else net.features(xn)
            mean.append(f.mean((2, 3)).cpu().numpy()); mx.append(f.amax((2, 3)).cpu().numpy())
            if k % 640 == 0:
                print(f"  {os.path.basename(cache)} {k}/{len(paths)}", flush=True)
    mean, mx = np.concatenate(mean), np.concatenate(mx)
    np.savez(cache, paths=np.array(paths), mean=mean, max=mx)
    return mean, mx


def _fit(X, y, l2):
    """Standardized L2 logistic regression (full batch LBFGS); returns a scoring function."""
    import torch
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    pw = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), dtype=torch.float32)  # balance the classes
    opt = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt, pos_weight=pw) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    W, B = w.detach().numpy(), float(b.detach())
    return lambda Z: (Z - mu) / sd @ W + B


def probe(Xtr, ytr, Xte):
    """L2 strength picked on a fixed 25% split of the TRAINING rows; then refit on all of them."""
    from exp0_eval import auc as _a
    idx = np.random.default_rng(0).permutation(len(ytr))
    va, fi = idx[: len(idx) // 4], idx[len(idx) // 4:]
    best = max((1e-4, 1e-3, 1e-2, 1e-1), key=lambda l2: _a(_fit(Xtr[fi], ytr[fi], l2)(Xtr[va]), ytr[va]))
    return _fit(Xtr, ytr, best)(Xte), best


def main():
    tr_paths, ytr = pick_train()
    te = nude_test(part="dev")
    te_paths, yte = [r["path"] for r in te], np.array([r["t_nude"] for r in te])
    groups = np.array([r["group"] for r in te])
    print(f"train {len(tr_paths)} ({ytr.sum()} nude, {(ytr == 0).sum()} hard negatives) | nude_test dev {len(te)} ({yte.sum()} nude)")
    for spec in sys.argv[1:]:
        name, s = spec.split("=", 1)
        mtr, xtr = features(s, tr_paths, f"ml/out/head_probe_{name}_train.npz")
        mte, xte = features(s, te_paths, f"ml/out/head_probe_{name}_dev.npz")
        for lab, A, B in (("mean", mtr, mte), ("mean+max", np.hstack([mtr, xtr]), np.hstack([mte, xte])), ("max", xtr, xte)):
            p, c = probe(A, ytr, B)
            a, lo, hi = auc_ci(p, yte)
            thr = np.sort(p[yte == 1])[int(np.floor(0.02 * yte.sum()))]
            fc = {g: f"{(p[(groups == g) & (yte == 0)] >= thr).mean():.0%}" for g in ("bikini", "lingerie", "shirtless_men")}
            print(f"{name:4s} {lab:9s} AUC {a:.3f} [{lo:.3f}-{hi:.3f}] (l2={c}) | @98% recall false covers {fc}", flush=True)


if __name__ == "__main__":
    main()
