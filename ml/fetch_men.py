"""Shirtless-man data (the v1 student failed on indoor shirtless men: training men were mostly in
swim trunks at the beach). Downloads a sample of man-only Open Images train photos, ranks them with
SigLIP zero-shot for "shirtless man", and copies the top candidates for Gemini v2 confirmation.

    ml/.venv/Scripts/python -I ml/fetch_men.py 3000 300
Then: label_gemini.py ml/data/men/cand --out ml/data/men/labels_gemini_v2.jsonl --prompt-version 2
"""
import csv
import io
import json
import os
import random
import shutil
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = "ml/data/men"
MAN, WOMAN = "/m/04yx4", "/m/03bt1vf"
MINORS = {"/m/05r655", "/m/01bl7v", "/m/0ytgt"}


def main(n_dl, n_pick):
    labs = defaultdict(set)
    for r in csv.reader(open("ml/data/openimages/meta/train-subset-imagelabels.csv", encoding="utf-8")):
        labs[r[0]].add(r[2])
    ids = sorted(i for i, ls in labs.items() if MAN in ls and not ls & ({WOMAN} | MINORS))
    random.Random(1).shuffle(ids)
    ids = ids[:n_dl]
    os.makedirs(f"{ROOT}/img", exist_ok=True)

    def get(i):
        p = f"{ROOT}/img/{i}.jpg"
        if os.path.exists(p):
            return p
        try:
            im = Image.open(io.BytesIO(urllib.request.urlopen(
                f"https://open-images-dataset.s3.amazonaws.com/train/{i}.jpg", timeout=30).read())).convert("RGB")
            im.thumbnail((512, 512))
            im.save(p, quality=88)
            return p
        except Exception:  # noqa: BLE001
            return None

    with ThreadPoolExecutor(24) as ex:
        paths = [p for p in ex.map(get, ids) if p]
    print("downloaded", len(paths))
    from teacher import embed
    import torch
    from transformers import AutoModel, AutoProcessor
    from exp0_zero_shot import feats
    x = embed(paths)
    mid = "google/siglip-base-patch16-224"
    model, proc = AutoModel.from_pretrained(mid, use_safetensors=True).eval(), AutoProcessor.from_pretrained(mid)
    prompts = ["This is a photo of a shirtless man.", "This is a photo of a man wearing a shirt."]
    with torch.no_grad():
        t = feats(model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
        t = (t / t.norm(dim=-1, keepdim=True)).numpy()
    z = x @ t.T
    score = z[:, 0] - z[:, 1]
    order = np.argsort(-score)
    os.makedirs(f"{ROOT}/cand", exist_ok=True)
    picked = [paths[i] for i in order[:n_pick]]
    for p in picked:
        shutil.copy(p, f"{ROOT}/cand/")
    # Every downloaded man-only photo is a usable "dressed man / no woman" example once the
    # teacher has seen the confirmed shirtless ones; record the pool.
    json.dump(paths, open(f"{ROOT}/pool.json", "w"))
    print("candidates for Gemini:", len(picked))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
