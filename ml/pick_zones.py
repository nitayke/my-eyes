"""Pick training images for Claude zone labels (docs/labeling-guide.md v4): the zones with no positives
yet (chest below the collarbones, bare back) and the known gap (skin through sheer fabric), plus random
women so the labels are not all positives.

    ml/.venv/Scripts/python ml/pick_zones.py ml/data/zones_claude 1200

Candidates come from SigLIP text queries on the cached embeddings (ml/out/emb_siglip.npz, teacher.py)
and Fashionpedia neckline attributes. Writes <out>/pool.jsonl {id, path, why} and <out>/batchNN.txt.
Only training rows (dataset.build(): test sets and leaks are already out). Images are not copied.
"""
import json
import os
import random
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import build  # noqa: E402

MODEL = "google/siglip-base-patch16-224"
QUERIES = {
    "chest": ["a photo of a woman wearing a deep v-neck top showing her chest",
              "a photo of a woman in a dress with a low plunging neckline",
              "a photo of a woman in a wide scoop neck top"],
    "back": ["a photo of a woman seen from behind wearing a backless dress",
             "a photo of a woman with an open back top, bare back visible"],
    "sheer": ["a photo of a woman wearing a sheer see-through mesh top",
              "a photo of a woman in a transparent lace dress, skin visible through the fabric"],
}
FP_NECK = {183: "v-neck", 186: "u-neck", 187: "sweetheart", 190: "scoop", 191: "square", 192: "plunging",
           184: "surplice", 201: "illusion", 193: "keyhole", 308: "cutout", 95: "halter dress", 9: "halter top"}
SHARE = {"chest": 0.35, "back": 0.2, "sheer": 0.15, "fp_neck": 0.15, "random_woman": 0.15}
BATCH = 50


def text_emb(prompts):
    from transformers import AutoModel, AutoProcessor
    model, proc = AutoModel.from_pretrained(MODEL, use_safetensors=True).eval(), AutoProcessor.from_pretrained(MODEL)
    with torch.no_grad():
        t = model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, truncation=True,
                                           return_tensors="pt"))
    t = getattr(t, "pooler_output", t)
    return torch.nn.functional.normalize(t, dim=-1).numpy()


def main():
    out, n = sys.argv[1], int(sys.argv[2])
    os.makedirs(out, exist_ok=True)
    rng = random.Random(0)
    rows = [r for r in build() if r.get("t_woman") != 0 and r.get("src") not in ("oi_neg",)]
    done = set()
    for f in ("pool.jsonl",):  # never re-pick an image already in a pool
        if os.path.exists(f"{out}/{f}"):
            done |= {json.loads(l)["path"] for l in open(f"{out}/{f}", encoding="utf-8")}
    rows = [r for r in rows if r["path"] not in done]
    z = np.load("ml/out/emb_siglip.npz")
    idx = {p: i for i, p in enumerate(z["paths"])}
    rows_e = [r for r in rows if r["path"] in idx]
    E = z["emb"][[idx[r["path"]] for r in rows_e]].astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    print(f"rows {len(rows)}, with embeddings {len(rows_e)}")
    picked, why = [], {}

    def take(paths, k, tag):
        for p in paths:
            if k <= 0:
                break
            if p not in why:
                why[p] = tag
                picked.append(p)
                k -= 1

    for tag, qs in QUERIES.items():
        s = (E @ text_emb(qs).T).max(1)
        order = np.argsort(-s)
        take([rows_e[i]["path"] for i in order], int(n * SHARE[tag]), tag)
    meta = json.load(open("ml/data/fashionpedia/meta/instances_attributes_train2020.json", encoding="utf-8"))
    fp = {}
    for a in meta["annotations"]:
        hit = [FP_NECK[i] for i in a.get("attribute_ids", []) if i in FP_NECK]
        if hit:
            fp[f"ml/data/fashionpedia/img512/{a['image_id']}.jpg"] = hit[0]
    have = {r["path"] for r in rows}
    fps = [p for p in fp if p in have]
    rng.shuffle(fps)
    take(fps, int(n * SHARE["fp_neck"]), "fp_neck")
    women = [r["path"] for r in rows if r.get("t_woman") == 1]
    rng.shuffle(women)
    take(women, n - len(picked), "random_woman")
    rng.shuffle(picked)
    with open(f"{out}/pool.jsonl", "a", encoding="utf-8", newline="\n") as f:
        start = len(done)
        for k, p in enumerate(picked):
            f.write(json.dumps(dict(id=f"z{start + k:05d}", path=p, why=why[p])) + "\n")
    pool = [json.loads(l) for l in open(f"{out}/pool.jsonl", encoding="utf-8")]
    new = pool[len(done):]
    nb = len([f for f in os.listdir(out) if f.startswith("batch")])
    for b in range(0, len(new), BATCH):
        with open(f"{out}/batch{nb + b // BATCH:02d}.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(f"{r['id']}\t{os.path.abspath(r['path'])}\n" for r in new[b:b + BATCH]))
    print(len(new), "picked:", Counter(why.values()), "batches", (len(new) + BATCH - 1) // BATCH)


if __name__ == "__main__":
    main()
