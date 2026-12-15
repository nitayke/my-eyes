"""SigLIP teacher: cached embeddings, linear heads per target, soft labels for every image.

Gemini is expensive, so it labels only a few hundred images; the teacher spreads that knowledge
to all images for free (distillation targets for the phone student, ml/train_student.py).

    ml/.venv/Scripts/python ml/teacher.py embed            # cache embeddings (slow once)
    ml/.venv/Scripts/python ml/teacher.py fit              # fit heads, eval on feed, write soft labels
    ml/.venv/Scripts/python ml/teacher.py pick 300         # pick images for Gemini (active learning)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS, build, feed_test, nude_test  # noqa: E402
from exp0_eval import auc, auc_ci, logreg_fast  # noqa: E402

MODEL = "google/siglip-base-patch16-224"
CACHE = "ml/out/emb_siglip.npz"


def load_cache():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=False)
        return dict(zip(z["paths"].tolist(), z["emb"]))
    return {}


def embed(paths):
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    from exp0_zero_shot import feats
    cache = load_cache()
    todo = [p for p in paths if p not in cache]
    if todo:
        torch.set_num_threads(8)
        model, proc = AutoModel.from_pretrained(MODEL, use_safetensors=True).eval(), AutoProcessor.from_pretrained(MODEL)
        with torch.no_grad():
            for k in range(0, len(todo), 64):
                part = todo[k:k + 64]
                e = feats(model.get_image_features(**proc(images=[Image.open(p).convert("RGB") for p in part],
                                                          return_tensors="pt")))
                e = (e / e.norm(dim=-1, keepdim=True)).numpy()
                cache.update(zip(part, e))
                if k % 1280 == 0:
                    print("embed", k, "/", len(todo), flush=True)
                    save(cache)
        save(cache)
    return np.stack([cache[p] for p in paths])


def save(cache):
    """Merge with what is on disk (another process may have added rows) and replace atomically."""
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    merged = {**load_cache(), **cache}
    tmp = CACHE + f".{os.getpid()}.tmp.npz"
    np.savez(tmp, paths=np.array(list(merged)), emb=np.stack(list(merged.values())))
    os.replace(tmp, CACHE)


def child_gate(rows, x, thr=0.3):
    """Drop untrusted images that SigLIP thinks show a child (minors never enter the data)."""
    import torch
    from transformers import AutoModel, AutoProcessor
    from exp0_zero_shot import feats
    model, proc = AutoModel.from_pretrained(MODEL, use_safetensors=True).eval(), AutoProcessor.from_pretrained(MODEL)
    prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
    with torch.no_grad():
        t = feats(model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
        t = (t / t.norm(dim=-1, keepdim=True)).numpy()
        z = (x @ t.T) * float(model.logit_scale.exp())
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    keep = [i for i, r in enumerate(rows) if r["trusted"] or p[i, 0] < thr]
    print(f"child gate: dropped {len(rows) - len(keep)} of {len(rows)}")
    return [rows[i] for i in keep], x[keep]


def fit(rows, x, boost=None):
    """Per target: logistic head on trusted labels plus positive-only weak labels.
    boost: optional path -> factor (dataset.boost_map()); trusted rows listed there are repeated round(factor) times."""
    heads = {}
    for t in TARGETS:
        idx = [i for i, r in enumerate(rows) if r[t] is not None]
        if boost:
            idx += [i for i in idx if rows[i]["trusted"] and rows[i]["path"] in boost
                    for _ in range(int(round(boost[rows[i]["path"]])) - 1)]
        y = np.array([rows[i][t] for i in idx], dtype=float)
        mu, sd = x.mean(0), x.std(0) + 1e-6
        w, b = logreg_fast((x[idx] - mu) / sd, y, l2=5.0)
        heads[t] = (w, b, mu, sd)
    return heads


def predict(heads, x):
    return {t: 1 / (1 + np.exp(-(((x - mu) / sd) @ w + b))) for t, (w, b, mu, sd) in heads.items()}


def main():
    cmd = sys.argv[1]
    rows = build()
    test = feed_test() + nude_test()
    if cmd == "embed":
        embed([r["path"] for r in rows] + [r["path"] for r in test])
        return
    x = embed([r["path"] for r in rows])
    xt = embed([r["path"] for r in test])
    rows, x = child_gate(rows, x)
    heads = fit(rows, x)
    if cmd == "fit":
        pt = predict(heads, xt)
        for t in TARGETS:
            m = np.array([r.get(t) is not None for r in test])
            y = np.array([r[t] for r in test if r.get(t) is not None], dtype=float)
            a, lo, hi = auc_ci(pt[t][m], y)
            print(f"teacher test AUC {t:10s} {a:.3f} [{lo:.3f}-{hi:.3f}]  (pos {int(y.sum())}/{len(y)})")
        p = predict(heads, x)
        with open("ml/out/soft_labels.jsonl", "w") as f:
            for i, r in enumerate(rows):
                f.write(json.dumps(dict(path=r["path"], src=r["src"], trusted=r["trusted"],
                                        **{t: r[t] for t in TARGETS},
                                        **{"soft_" + t: round(float(p[t][i]), 4) for t in TARGETS})) + "\n")
        print("soft labels for", len(rows))
    elif cmd == "pick":
        # Most uncertain untrusted images on the women thresholds, plus likely swimwear/men candidates.
        n = int(sys.argv[2])
        p = predict(heads, x)
        cand = [i for i, r in enumerate(rows) if not r["trusted"]]
        unc = sorted(cand, key=lambda i: min(abs(p["t_reveal"][i] - 0.5), abs(p["t_casual"][i] - 0.5)))
        pick = unc[:n]
        print("\n".join(rows[i]["path"] for i in pick))


if __name__ == "__main__":
    main()
