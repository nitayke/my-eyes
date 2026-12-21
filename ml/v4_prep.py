"""Locked test v4, phone part (21 Dec 2026): cut photo regions from the collect_v4.sh dumps, drop anything that may
show a minor (deleted unviewed: SigLIP child prob > 0.05 on the Commons nudity queries `cm_*`, as fetch_commons;
> 0.5 elsewhere, where 0.10 removed 27 of 52 YouTube regions of adults; labelers still skip minors in swimwear), drop near-copies of training images
(SigLIP cos >= 0.95: a leak) and of each other, then write labeling batches for agents (TASK.md next to them).

    ml/.venv/Scripts/python ml/v4_prep.py [dump root] [out]
Defaults: apps/android-spike/tools/build/v4_phone -> apps/android-spike/tools/build/v4_label
Split by query folder: names starting with d_ are dev, all others test (manifest.json).
Phone screens stay on this PC (gitignored tools/build); labels by agents per docs/labeling-guide.md.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "ml")
LONG_SIDE = 2460   # Redmi 13 screen pixels; screen.jpg is half size
MIN_SIDE = 150
CHILD_THR_NUDE, CHILD_THR = 0.05, 0.50
LEAK_COS = 0.95
BATCH = 50


def cut(root, out):
    os.makedirs(f"{out}/img", exist_ok=True)
    rows = []
    for scan in sorted(glob.glob(f"{root}/*/*/scan.json")):
        d = os.path.dirname(scan)
        q, n = os.path.relpath(d, root).replace("\\", "/").split("/")
        s = json.load(open(scan, encoding="utf-8"))
        screen = Image.open(f"{d}/screen.jpg").convert("RGB")
        k = max(screen.size) / LONG_SIDE
        for j, r in enumerate(s.get("regions", [])):
            x0, y0, x1, y1 = r
            if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
                continue
            i = f"{q}_{n}_{j}"
            p = f"{out}/img/{i}.jpg"
            if not os.path.exists(p):
                screen.crop((round(x0 * k), round(y0 * k), round(x1 * k), round(y1 * k))).save(p, quality=92)
            rows.append(dict(id=i, path=p, query=q, dump=n, region=r, part="dev" if q.startswith("d_") else "test"))
    return rows


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "apps/android-spike/tools/build/v4_phone"
    out = sys.argv[2] if len(sys.argv) > 2 else "apps/android-spike/tools/build/v4_label"
    rows = cut(root, out)
    print(f"cut {len(rows)} regions from {len({r['query'] for r in rows})} queries")
    import torch
    from transformers import AutoModel, AutoProcessor
    from exp0_zero_shot import feats
    from teacher import MODEL, embed
    x = embed([r["path"] for r in rows])
    model, proc = AutoModel.from_pretrained(MODEL, use_safetensors=True).eval(), AutoProcessor.from_pretrained(MODEL)
    prompts = ["This is a photo of a child.", "This is a photo of an adult.", "This is a photo with no people."]
    with torch.no_grad():
        t = feats(model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
        t = (t / t.norm(dim=-1, keepdim=True)).numpy()
    z = (x @ t.T) * float(model.logit_scale.exp())
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    # training vectors (every cached path that is not a locked/test file of this set)
    c = np.load("ml/out/emb_siglip.npz", allow_pickle=False)
    own = {r["path"] for r in rows}
    m = np.array([q.startswith("ml/data/") for q in c["paths"]])
    tr = c["emb"][m].astype(np.float32)
    keep, kept_x, stats = [], [], dict(child=0, leak=0, dup=0)
    for r, v, q in zip(rows, x, p):
        thr = CHILD_THR_NUDE if r["query"].lstrip("d_").startswith("cm_") else CHILD_THR
        if q[0] > thr and q[2] < 0.5:  # may show a minor: delete unviewed
            os.remove(r["path"]); stats["child"] += 1; continue
        if float((tr @ v).max()) >= LEAK_COS:
            stats["leak"] += 1; continue
        if kept_x and float((np.array(kept_x) @ v).max()) >= LEAK_COS:
            stats["dup"] += 1; continue
        keep.append(r); kept_x.append(v)
    print(f"dropped {stats}; kept {len(keep)} (test {sum(r['part'] == 'test' for r in keep)}, "
          f"dev {sum(r['part'] == 'dev' for r in keep)})")
    json.dump(keep, open(f"{out}/manifest.json", "w", newline="\n"), indent=0)
    for b in range(0, len(keep), BATCH):
        with open(f"{out}/batch_{b // BATCH + 1:02d}.txt", "w", newline="\n") as f:
            for r in keep[b:b + BATCH]:
                f.write(f"{r['id']}\t{os.path.abspath(r['path'])}\n")
    print(f"{(len(keep) + BATCH - 1) // BATCH} batches of up to {BATCH} in {out}")


if __name__ == "__main__":
    main()
