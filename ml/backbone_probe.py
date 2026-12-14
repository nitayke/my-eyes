"""Which pretrained backbone starts with the best features for level 2? (linear probe on frozen features)

Student D / v8 (MobileNetV4) start far behind v7 (MobileNetV3 Large) and never close the gap (RESULTS.md, 13 Dec).
This asks whether the pretrained features themselves are worse, and screens other commercially licensed backbones:
every backbone is frozen, its last feature map is mean- and max-pooled, and an L2 logistic probe is fit on
L2 = max(t_reveal, t_nude) from build() hard labels, then scored on feed_test dev (the kernel dev: 579 rows, 214 L2 pos).

    ml/.venv/Scripts/python ml/backbone_probe.py [--n-per-class 4000] [--only mv3l,mv4m]

One pass over the images feeds every backbone; features are cached in ml/out/backbone_probe/<name>.npz.
A good probe score only screens candidates: phone speed comes next, then a real training run.
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import build, feed_test  # noqa: E402
from exp0_eval import auc, auc_ci  # noqa: E402
from head_probe import probe  # noqa: E402
from train_student import letterbox, to_tensor  # noqa: E402

OUT = "ml/out/backbone_probe"
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))

# name -> (kind, model id, input size). All weights: Apache-2.0 / MIT / BSD (torchvision).
CANDIDATES = {
    "mv3l": ("tv", "mobilenet_v3_large", 320),                 # v7's exact init (torchvision IMAGENET1K_V2)
    "mv3l_224": ("tv", "mobilenet_v3_large", 224),
    "mv4s": ("timm", "mobilenetv4_conv_small", 320),           # v8 / C init (timm default tag)
    "mv4m": ("timm", "mobilenetv4_conv_medium", 320),          # D init (timm default tag)
    "mv4m_in12k": ("timm", "mobilenetv4_conv_medium.e180_r384_in12k", 320),   # the M2 candidate
    "lcnetv2_base": ("timm", "lcnetv2_base.ssld_in1k", 320),
    "hgnetv2_b0": ("timm", "hgnetv2_b0.ssld_stage2_ft_in1k", 320),
    "repvit_m0_9": ("timm", "repvit_m0_9.dist_450e_in1k", 320),
    "efficientvit_m2": ("timm", "efficientvit_m2.r224_in1k", 224),   # attention biases are tied to 224
    "starnet_s2": ("timm", "starnet_s2.in1k", 320),
    "tinyclip_8m": ("hf", "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M", 224),
}


def l2(r):
    v = [x for x in (r.get("t_reveal"), r.get("t_nude")) if x is not None]
    return max(v) if v else None


def pick(n_per_class):
    rows = [r for r in build() if os.path.exists(r["path"]) and l2(r) is not None]
    pos = [r for r in rows if l2(r) == 1]
    neg = [r for r in rows if l2(r) == 0]
    rnd = random.Random(0)
    rnd.shuffle(pos), rnd.shuffle(neg)
    tr = pos[:n_per_class] + neg[:n_per_class]
    dev = [r for r in feed_test(part="dev") if l2(r) is not None]
    return [r["path"] for r in tr], np.array([l2(r) for r in tr]), [r["path"] for r in dev], np.array([l2(r) for r in dev])


class Backbone(torch.nn.Module):
    def __init__(self, kind, mid, size):
        super().__init__()
        self.kind, self.size = kind, size
        mean, std = IMNET
        if kind == "tv":
            from torchvision import models
            self.m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2).features
        elif kind == "timm":
            import timm
            self.m = timm.create_model(mid, pretrained=True, num_classes=0)
            cfg = timm.data.resolve_data_config({}, model=self.m)
            mean, std = cfg["mean"], cfg["std"]
        else:
            from transformers import CLIPVisionModel
            self.m = CLIPVisionModel.from_pretrained(mid)
            mean, std = CLIP
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.params = sum(p.numel() for p in self.m.parameters()) / 1e6

    @torch.no_grad()
    def forward(self, x):   # x: RGB 0..1 at 320 letterbox
        if self.size != x.shape[-1]:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        if self.kind == "hf":
            o = self.m(pixel_values=x)
            t = o.last_hidden_state[:, 1:]                          # patch tokens
            return torch.cat([t.mean(1), t.amax(1)], 1), o.pooler_output
        f = self.m(x) if self.kind == "tv" else self.m.forward_features(x)
        if f.dim() == 3:                                              # tokens [B, N, C]
            return torch.cat([f.mean(1), f.amax(1)], 1), None
        return torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1), None


def extract(names, paths, bs=32):
    """One pass over the images; returns {name: (meanmax [N, 2C], extra or None)} and seconds per model."""
    torch.set_num_threads(os.cpu_count() or 8)
    nets = {}
    for n in names:
        nets[n] = Backbone(*CANDIDATES[n]).eval()
        print(f"  loaded {n}: {nets[n].params:.1f}M params at {nets[n].size}", flush=True)
    feats = {n: ([], []) for n in names}
    secs = {n: 0.0 for n in names}
    t0 = time.time()
    for k in range(0, len(paths), bs):
        x = torch.stack([to_tensor(letterbox(Image.open(p).convert("RGB"))) for p in paths[k:k + bs]])
        for n, net in nets.items():
            t = time.time()
            a, b = net(x)
            secs[n] += time.time() - t
            feats[n][0].append(a.numpy())
            if b is not None:
                feats[n][1].append(b.numpy())
        if k % (bs * 20) == 0:
            print(f"  {k}/{len(paths)} images, {time.time() - t0:.0f} s", flush=True)
    out = {n: (np.concatenate(a), np.concatenate(b) if b else None) for n, (a, b) in feats.items()}
    return out, {n: 1000 * s / len(paths) for n, s in secs.items()}, {n: nets[n].params for n in names}


def boot_diff(p, q, y, n=2000):
    """Paired bootstrap of AUC(p) - AUC(q) over dev rows: mean and 95% CI."""
    rng = np.random.default_rng(0)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            d.append(auc(p[i], y[i]) - auc(q[i], y[i]))
    d = np.array(d)
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def fpr_at(s, y, recall):
    pos = np.sort(s[y == 1])
    thr = pos[int(np.floor((1 - recall) * len(pos) + 1e-9))]
    return float((s[y == 0] >= thr).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=4000)
    ap.add_argument("--only", default="", help="comma-separated subset of CANDIDATES")
    args = ap.parse_args()
    names = args.only.split(",") if args.only else list(CANDIDATES)
    os.makedirs(OUT, exist_ok=True)
    tr_p, ytr, dv_p, ydv = pick(args.n_per_class)
    paths = tr_p + dv_p
    print(f"train {len(tr_p)} ({ytr.sum()} L2 pos) | feed_test dev {len(dv_p)} ({ydv.sum()} L2 pos)", flush=True)
    todo = [n for n in names if not (os.path.exists(f"{OUT}/{n}.npz")
                                     and list(np.load(f"{OUT}/{n}.npz")["paths"]) == paths)]
    if todo:
        feats, ms, params = extract(todo, paths)
        for n in todo:
            a, b = feats[n]
            np.savez(f"{OUT}/{n}.npz", paths=np.array(paths), meanmax=a, extra=b if b is not None else np.zeros((0,)),
                     ms=ms[n], params=params[n])
    ntr = len(tr_p)
    scores, rows = {}, []
    for n in names:
        z = np.load(f"{OUT}/{n}.npz")
        X = z["meanmax"]
        c = X.shape[1] // 2
        variants = [("mean", X[:, :c]), ("mean+max", X)]
        if z["extra"].size:
            variants.append(("cls", z["extra"]))
        for lab, A in variants:
            p, l2c = probe(A[:ntr], ytr, A[ntr:])
            a, lo, hi = auc_ci(p, ydv)
            scores[(n, lab)] = p
            rows.append((n, lab, a, lo, hi, fpr_at(p, ydv, 0.95), fpr_at(p, ydv, 0.98), float(z["params"]), float(z["ms"]), c))
            print(f"{n:16s} {lab:9s} AUC {a:.3f} [{lo:.3f}-{hi:.3f}] FPR@95 {rows[-1][5]:.0%} FPR@98 {rows[-1][6]:.0%} "
                  f"| {float(z['params']):.1f}M, {c} ch, PC CPU {float(z['ms']):.1f} ms/img (l2={l2c})", flush=True)
    if ("mv3l", "mean+max") in scores:
        print("\npaired bootstrap vs mv3l mean+max (L2 AUC difference, 95% CI):")
        ref = scores[("mv3l", "mean+max")]
        for (n, lab), p in scores.items():
            if lab == "mean+max" and n != "mv3l":
                m, lo, hi = boot_diff(p, ref, ydv)
                print(f"  {n:16s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]", flush=True)


if __name__ == "__main__":
    main()
