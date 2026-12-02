"""Stage 0b: measure, on public images labeled by Gemini, how well each backbone separates the
agreed exposure classes, per filter threshold. No manual labels needed.

Backbones:
  - siglip:  SigLIP base 224, zero-shot (class prompts) and a linear probe on its embeddings
             (upper bound of what a teacher-quality representation gives);
  - mnv3s@N: MobileNetV3-Small (ImageNet, the size we can ship), frozen features + linear probe,
             at input N px. Fine-tuning will do better than a frozen probe, so this is a floor.
Probe AUC uses 5-fold cross-validation.

    ml/.venv/Scripts/python -I ml/exp0_public.py
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp0_eval import MEN, WOMEN, auc, logreg  # noqa: E402
from exp0_zero_shot import CLASSES, TEMPLATE, feats  # noqa: E402

LEVEL = {"modest": "level 4", "casual": "level 3", "revealing": "level 2", "nude": "level 1"}


def cv_probe(x, y, folds=5, seed=0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    out = np.zeros(len(y))
    for f in range(folds):
        te = order[f::folds]
        tr = np.setdiff1d(order, te)
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
        w, b = logreg((x[tr] - mu) / sd, y[tr], l2=5.0, iters=800, lr=0.3)
        out[te] = ((x[te] - mu) / sd) @ w + b
    return out


@torch.no_grad()
def siglip_feats(paths, model_id):
    from transformers import AutoModel, AutoProcessor
    model = AutoModel.from_pretrained(model_id, use_safetensors=True).eval()
    proc = AutoProcessor.from_pretrained(model_id)
    prompts, groups = [], []
    for g, cs in CLASSES.items():
        for c, p in cs.items():
            prompts.append(TEMPLATE.format(p))
            groups.append(g)
    t = proc(text=prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
    txt = feats(model.get_text_features(**t))
    txt = txt / txt.norm(dim=-1, keepdim=True)
    embs, ge = [], {"women": [], "men": []}
    for k in range(0, len(paths), 32):
        ims = [Image.open(p).convert("RGB") for p in paths[k:k + 32]]
        e = feats(model.get_image_features(**proc(images=ims, return_tensors="pt")))
        e = e / e.norm(dim=-1, keepdim=True)
        embs.append(e.numpy())
        lg = ((e @ txt.T) * model.logit_scale.exp()).numpy()
        i = 0
        for g, cs in CLASSES.items():
            z = lg[:, i:i + len(cs)]
            p = np.exp(z - z.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            ge[g].append(np.stack([p[:, j:].sum(1) for j in range(1, len(cs))], 1))
            i += len(cs)
    return np.concatenate(embs), {g: np.concatenate(v) for g, v in ge.items()}


@torch.no_grad()
def mnv3_feats(paths, size):
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    for k in range(0, len(paths), 32):
        ims = []
        for p in paths[k:k + 32]:
            # Same as the app: keep aspect, pad right/bottom to a square.
            im = Image.open(p).convert("RGB")
            im.thumbnail((size, size))
            canvas = Image.new("RGB", (size, size))
            canvas.paste(im, (0, 0))
            ims.append(torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255).permute(2, 0, 1))
        x = (torch.stack(ims) - mean) / std
        f = m.features(x)
        # Global average + max pooling keeps small regions (a person in a corner) visible.
        out.append(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="ml/data/openimages")
    ap.add_argument("--labels", default="labels_gemini.jsonl")
    ap.add_argument("--siglip", default="google/siglip-base-patch16-224")
    ap.add_argument("--sizes", default="160,224,320")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(args.root, args.labels), encoding="utf-8")]
    rows = [r for r in rows if not r.get("drop") and "women" in r]
    paths = [os.path.join(args.root, "img", r["id"] + ".jpg") for r in rows]
    w = np.array([WOMEN.index(r["women"]) for r in rows])
    m = np.array([MEN.index(r["men"]) for r in rows])
    print(f"{len(rows)} images. women:", {c: int((w == k).sum()) for k, c in enumerate(WOMEN)},
          "men:", {c: int((m == k).sum()) for k, c in enumerate(MEN)})

    feats_by, zero = {}, None
    emb, zero = siglip_feats(paths, args.siglip)
    feats_by["siglip probe"] = emb
    for s in [int(v) for v in args.sizes.split(",")]:
        feats_by[f"mnv3s@{s} probe"] = mnv3_feats(paths, s)

    tasks = [(f"women >= {WOMEN[k]} ({LEVEL[WOMEN[k]]})", (w >= k).astype(float), zero["women"][:, k - 1])
             for k in range(1, len(WOMEN))]
    tasks += [(f"men >= {MEN[k]}", (m >= k).astype(float), zero["men"][:, k - 1]) for k in range(1, len(MEN))]
    cols = ["siglip zero-shot"] + list(feats_by)
    print("\nROC AUC (0.5 = coin flip, 1.0 = perfect)")
    print(f"{'threshold':34s} {'pos':>4s} " + " ".join(f"{c:>17s}" for c in cols))
    summary = {}
    for name, y, z in tasks:
        n = int(y.sum())
        if n < 5 or len(y) - n < 5:
            print(f"{name:34s} {n:4d}  (too few positives to measure)")
            continue
        vals = [auc(z, y)] + [auc(cv_probe(f, y), y) for f in feats_by.values()]
        summary[name] = dict(zip(cols, [round(float(v), 3) for v in vals]), pos=n)
        print(f"{name:34s} {n:4d} " + " ".join(f"{v:17.2f}" for v in vals))
    os.makedirs("ml/out/exp0", exist_ok=True)
    json.dump(summary, open("ml/out/exp0/public_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
