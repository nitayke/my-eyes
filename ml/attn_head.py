"""Attention-pooling teacher head on frozen SigLIP-base patch tokens (ml/patch_embed.py).

SigLIP already pools its patches with a learned attention probe (MAP head) tuned for captions.
Here that head is re-trained for our targets (initialized from SigLIP's own weights), so it can
attend to the person in a busy screenshot crop instead of the whole-image summary. CPU, minutes.
Writes ml/out/attn_scores.json {path: [5 targets]} for ml/vlm_eval.py --scores.

    ml/.venv/Scripts/python ml/attn_head.py
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS, build, feed_test, nude_test  # noqa: E402
from exp0_eval import auc  # noqa: E402
from teacher import MODEL  # noqa: E402

NOPEOPLE = ("oi_neg", "oi_big_neg")


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import SiglipVisionModel
        self.pool = SiglipVisionModel.from_pretrained(MODEL).vision_model.head  # MAP head, pretrained
        self.out = torch.nn.Linear(768, len(TARGETS))

    def forward(self, h):
        return self.out(self.pool(h))


def main(epochs=int(os.environ.get("EPOCHS", 4))):
    torch.manual_seed(0)
    X = np.load("ml/out/patch_siglip.npy", mmap_mode="r")
    idx = {p: i for i, p in enumerate(json.load(open("ml/out/patch_paths.json")))}
    rows = [r for r in build() if r["path"] in idx and any(r.get(t) is not None for t in TARGETS)]
    test = [r for r in feed_test() + nude_test() if r["path"] in idx]
    Y = torch.tensor([[-1.0 if r.get(t) is None else float(r[t]) for t in TARGETS] for r in rows])
    ri = np.array([idx[r["path"]] for r in rows])
    nop = np.array([r.get("src") in NOPEOPLE for r in rows])
    w = np.where(nop, 0.10 / max(nop.sum(), 1), 0.90 / max((~nop).sum(), 1))
    lab = Y >= 0
    pos, neg = ((Y == 1) & lab).sum(0).float(), ((Y == 0) & lab).sum(0).float()
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=(neg / pos.clamp(min=1)).clamp(1, 10), reduction="none")
    net = Head()
    opt = torch.optim.AdamW([{"params": net.pool.parameters(), "lr": 1e-4},
                             {"params": net.out.parameters(), "lr": 1e-3}], weight_decay=0.05)
    torch.set_num_threads(8)
    per_epoch, bs = 24000, 256
    xt = torch.tensor(np.stack([X[idx[r["path"]]] for r in test]).astype(np.float32))
    for ep in range(1, epochs + 1):
        net.train()
        pick = np.random.default_rng(ep).choice(len(rows), per_epoch, p=w / w.sum())
        for k in range(0, per_epoch, bs):
            b = np.sort(pick[k:k + bs])
            h = torch.tensor(X[ri[b]].astype(np.float32))
            y = Y[b]
            m = (y >= 0).float()
            loss = (bce(net(h), y.clamp(min=0)) * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = torch.sigmoid(torch.cat([net(xt[k:k + 512]) for k in range(0, len(xt), 512)])).numpy()
        g = lambda t: np.array([np.nan if r.get(t) is None else r[t] for r in test], float)  # noqa: E731
        nt = np.array(["/nude_test/" in r["path"] for r in test])
        y2 = np.fmax(g("t_reveal"), g("t_nude"))
        m2 = ~np.isnan(y2) & ~nt
        print(f"epoch {ep} loss {loss.item():.3f} L2 AUC {auc(np.maximum(p[:, 2], p[:, 4])[m2], y2[m2]):.3f} | " +
              " ".join(f"{t[2:]} {auc(p[~np.isnan(g(t)), j], g(t)[~np.isnan(g(t))]):.3f}" for j, t in enumerate(TARGETS)),
              flush=True)
    json.dump({r["path"]: p[i].round(4).tolist() for i, r in enumerate(test)}, open("ml/out/attn_scores.json", "w"))
    torch.save(net.state_dict(), "ml/out/attn_head.pt")


if __name__ == "__main__":
    main()
