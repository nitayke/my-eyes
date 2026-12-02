"""Turn Fashionpedia human attributes into the v2 visible-skin labels (docs/ml-modesty-plan.md §4, §6).

No Gemini: the garment attributes are human labels. Gender and age, which Fashionpedia lacks, come
from a local SigLIP zero-shot gate (free); images that look like a child or not clearly one woman
are dropped. A small random sample can later be audited with Gemini (label_gemini.py v2).

Only images whose own license allows commercial use and adaptation are kept (no NC, no ND,
no "all rights reserved"). Each label is True / False / None (unknown -> masked in the loss).

    ml/.venv/Scripts/python -I ml/build_fashionpedia.py
"""
import io
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

ROOT = "ml/data/fashionpedia"
OK_LICENSES = {0, 1, 6, 7, 8, 9, 10}  # BY, BY-SA, public domain, unsplash, pexels, freestocks, burst

TOPS = {"shirt, blouse", "top, t-shirt, sweatshirt", "sweater", "cardigan", "jacket", "vest", "coat", "dress",
        "jumpsuit", "sleeve", "neckline"}
LOWERS = {"pants", "shorts", "skirt", "dress", "jumpsuit"}
SHOULDER = {"sleeveless", "off-the-shoulder", "one shoulder", "tank (top)", "tube (top)", "halter (top)",
            "halter (dress)", "halter (neck)", "straight across (neck)"}
LONG_SLEEVE = {"elbow-length", "three quarter (length)", "wrist-length"}
SHORT_LOWER = {"micro (length)", "mini (length)"}
LONG_LOWER = {"knee (length)", "below the knee (length)", "midi", "maxi (length)", "floor (length)"}


def labels_for(anns, cat, att):
    """Per-image v2 labels from per-mask categories and attributes."""
    garments = [(cat[a["category_id"]], {att[i] for i in a.get("attribute_ids", [])}) for a in anns]
    all_atts = set().union(*(g[1] for g in garments)) if garments else set()
    tops = [g for g in garments if g[0] in TOPS]
    lowers = [g for g in garments if g[0] in LOWERS]
    out = {}
    out["shoulder_skin"] = True if all_atts & SHOULDER else (False if tops else None)
    out["belly_skin"] = True if "crop (top)" in all_atts else None  # absence is not evidence
    out["cleavage"] = True if "plunging (neckline)" in all_atts else None
    short_lower = any(g[1] & SHORT_LOWER for g in lowers)
    out["upper_thigh_skin"] = True if short_lower else (
        False if lowers and all(g[0] == "pants" or g[1] & (LONG_LOWER | {"above-the-knee (length)"}) for g in lowers)
        else None)
    above = short_lower or any(g[0] == "shorts" or "above-the-knee (length)" in g[1] for g in lowers)
    out["above_knee"] = True if above else (
        False if lowers and all(g[0] == "pants" or g[1] & LONG_LOWER for g in lowers) else None)
    if out["shoulder_skin"] or "short (length)" in all_atts and any(g[0] == "sleeve" for g in garments) \
            or "cap (sleeve)" in all_atts:
        out["upper_arm_skin"] = True
    elif tops and all_atts & LONG_SLEEVE and not all_atts & {"short (length)"}:
        out["upper_arm_skin"] = False
    else:
        out["upper_arm_skin"] = None
    out["swimwear_or_underwear"] = None  # Fashionpedia has no swimwear category; Open Images covers it
    out["nudity"] = False
    return out


def main():
    meta = json.load(open(f"{ROOT}/meta/instances_attributes_train2020.json", encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in meta["categories"]}
    att = {a["id"]: a["name"] for a in meta["attributes"]}
    anns = defaultdict(list)
    for a in meta["annotations"]:
        anns[a["image_id"]].append(a)
    imgs = [i for i in meta["images"] if i["license"] in OK_LICENSES]
    if len(sys.argv) > 1:  # optional sample size for pilots: build_fashionpedia.py 400
        import random
        random.Random(0).shuffle(imgs)
        imgs = imgs[:int(sys.argv[1])]
    print(f"{len(meta['images'])} images, {len(imgs)} with commercial-OK licenses")

    os.makedirs(f"{ROOT}/img", exist_ok=True)
    zf = zipfile.ZipFile(f"{ROOT}/train2020.zip")
    names = {os.path.basename(n): n for n in zf.namelist() if n.endswith(".jpg")}
    rows = []
    for im in imgs:
        dst = f"{ROOT}/img/{im['id']}.jpg"
        if not os.path.exists(dst):
            src = names.get(im["file_name"])
            if not src:
                continue
            pic = Image.open(io.BytesIO(zf.read(src))).convert("RGB")
            pic.thumbnail((768, 768))
            pic.save(dst, quality=90)
        rows.append(dict(id=str(im["id"]), license=im["license"], url=im.get("original_url"),
                         **labels_for(anns[im["id"]], cat, att)))
    print("extracted", len(rows))

    gate(rows)
    kept = [r for r in rows if not r["drop"]]
    with open(f"{ROOT}/labels.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"kept {len(kept)} of {len(rows)} after the woman/adult gate")
    for k in ("shoulder_skin", "belly_skin", "cleavage", "upper_thigh_skin", "above_knee", "upper_arm_skin"):
        print(f"  {k:18s}", dict(Counter(str(r[k]) for r in kept)))


def gate(rows, batch=64):
    """Local SigLIP zero-shot: keep images of an adult woman; drop men-only and child images."""
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from exp0_zero_shot import feats
    from transformers import AutoModel, AutoProcessor
    mid = "google/siglip-base-patch16-224"
    model, proc = AutoModel.from_pretrained(mid, use_safetensors=True).eval(), AutoProcessor.from_pretrained(mid)
    prompts = ["This is a photo of an adult woman.", "This is a photo of an adult man.",
               "This is a photo of a child.", "This is a photo of clothes with no person."]
    with torch.no_grad():
        t = feats(model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64,
                                                  return_tensors="pt")))
        t = t / t.norm(dim=-1, keepdim=True)
        for k in range(0, len(rows), batch):
            part = rows[k:k + batch]
            ims = [Image.open(f"{ROOT}/img/{r['id']}.jpg").convert("RGB") for r in part]
            e = feats(model.get_image_features(**proc(images=ims, return_tensors="pt")))
            e = e / e.norm(dim=-1, keepdim=True)
            p = torch.softmax((e @ t.T) * model.logit_scale.exp(), -1).numpy()
            for r, q in zip(part, p):
                r["p_woman"], r["p_man"], r["p_child"] = (round(float(v), 3) for v in q[:3])
                r["drop"] = bool(q[2] > 0.1 or max(q[0], q[1]) < 0.6)  # child, or no clear adult
                r["gender"] = "woman" if q[0] >= q[1] else "man"
            if k % 1280 == 0:
                print("gate", k, "/", len(rows))


if __name__ == "__main__":
    main()
