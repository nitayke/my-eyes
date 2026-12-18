"""Mine hard-negative modest-woman & dressed-man photos from Open Images v7 (zero rate limit, S3 CC-BY).

1. Reads local `ml/data/openimages/meta/oidv7-val-annotations-human-imagelabels.csv` and
   `train-subset-imagelabels.csv` for human-verified Woman + modest clothing (Dress/Coat/Jacket/Suit/Scarf/Outerwear)
   or Man + dressed clothing (Suit/Coat/Jacket/Tie), excluding swimwear/lingerie/miniskirt/children.
2. Excludes any ImageID already present anywhere in `ml/data/`.
3. Downloads up to `--n` candidates from Open Images S3 (16 threads, max side 512).
4. Runs strict SigLIP child gate (`thr=0.10`), then scores all survivors with `f13_ema` to mine
   the hardest false positives (`t_strong >= 0.25` or `t_reveal >= 0.50`) for Gemini labeling!

    ml/.venv/Scripts/python -I ml/mine_oi_modest.py --n 1500
"""
import argparse
import csv
import glob
import io
import json
import os
import random
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_commons as fc  # noqa: E402
import train_student  # noqa: E402
from train_student import evaluate, load_net  # noqa: E402

OI_META = "ml/data/openimages/meta"
OUT = "ml/data/oi_modest_hard"
CKPT = "ml/out/f13_mv4s_ta_f11_ft8_30ep/best_ema.pt"

MODEST_CLOTHES = {"Dress", "Coat", "Jacket", "Suit", "Outerwear", "Scarf", "Trousers", "Jeans", "Blouse", "Shirt"}
MAN_CLOTHES = {"Suit", "Coat", "Jacket", "Tie", "Outerwear", "Shirt"}
EXCLUDE = {
    "Swimwear", "Bikini", "Lingerie", "Brassiere", "Underpants", "Miniskirt", "Shorts", "Tank top",
    "Girl", "Boy", "Child", "Baby", "Infant", "Toddler", "Doll", "Toy", "Sculpture", "Statue", "Painting",
}


def existing_ids():
    seen = set()
    for p in glob.glob("ml/data/**/*.jpg", recursive=True):
        stem = os.path.splitext(os.path.basename(p))[0]
        if len(stem) == 16:
            seen.add(stem)
    return seen


def collect_candidates(seen):
    names = {r[0]: r[1] for r in csv.reader(open(f"{OI_META}/oidv7-class-descriptions.csv", encoding="utf-8"))}
    cands = []  # (split, image_id, kind)
    sources = [
        ("validation", f"{OI_META}/oidv7-val-annotations-human-imagelabels.csv"),
        ("train", f"{OI_META}/train-subset-imagelabels.csv"),
    ]
    for split, csv_path in sources:
        if not os.path.exists(csv_path):
            continue
        pos = defaultdict(set)
        with open(csv_path, encoding="utf-8") as fh:
            first = fh.readline()
            fh.seek(0)
            if first.startswith("ImageID,"):
                for r in csv.DictReader(fh):
                    if r.get("Confidence") == "1":
                        lbl = names.get(r["LabelName"])
                        if lbl:
                            pos[r["ImageID"]].add(lbl)
            else:
                for row in csv.reader(fh):
                    if len(row) >= 4 and row[3] == "1":
                        lbl = names.get(row[2])
                        if lbl:
                            pos[row[0]].add(lbl)
        n_w, n_m = 0, 0
        for iid, lbls in pos.items():
            if iid in seen or (lbls & EXCLUDE):
                continue
            if "Woman" in lbls and (split == "train" or (lbls & MODEST_CLOTHES)):
                cands.append((split, iid, "woman_modest"))
                n_w += 1
            elif "Man" in lbls and "Woman" not in lbls and (split == "train" or (lbls & MAN_CLOTHES)):
                cands.append((split, iid, "man_dressed"))
                n_m += 1
        print(f"OI {split}: {n_w} woman_modest + {n_m} man_dressed fresh candidates", flush=True)
    return cands


def download_one(item):
    split, iid, kind = item
    p = f"{OUT}/pool/{iid}.jpg"
    if not os.path.exists(p):
        url = f"https://open-images-dataset.s3.amazonaws.com/{split}/{iid}.jpg"
        try:
            data = urllib.request.urlopen(url, timeout=20).read()
            im = Image.open(io.BytesIO(data)).convert("RGB")
            if min(im.size) < 160:
                return None
            im.thumbnail((512, 512))
            im.save(p, quality=88)
        except Exception:
            return None
    return dict(id=iid, split=split, kind=kind, path=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200, help="number of candidates to download and mine")
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()
    os.makedirs(f"{OUT}/pool", exist_ok=True)
    os.makedirs(f"{OUT}/img", exist_ok=True)

    seen = existing_ids()
    print(f"Existing 16-char OI IDs in ml/data: {len(seen)}", flush=True)
    cands = collect_candidates(seen)
    rng = random.Random(a.seed)
    # 75% woman_modest, 25% man_dressed
    w_cands = [c for c in cands if c[2] == "woman_modest"]
    m_cands = [c for c in cands if c[2] == "man_dressed"]
    rng.shuffle(w_cands)
    rng.shuffle(m_cands)
    pick = w_cands[: int(a.n * 0.75)] + m_cands[: int(a.n * 0.25)]
    print(f"Downloading {len(pick)} candidates from Open Images S3...", flush=True)

    with ThreadPoolExecutor(16) as ex:
        got = [r for r in ex.map(download_one, pick) if r]
    print(f"Downloaded {len(got)} images; running strict child gate (0.10)...", flush=True)
    kept = fc.child_gate(got, thr=0.10)
    print(f"After child gate: {len(kept)} images; scoring with f13_ema...", flush=True)
    if not kept:
        return

    os.environ["OUTPUTS"] = "zones"
    train_student.SIZE = 320
    net = load_net(CKPT)
    _, P = evaluate(net, kept, bs=64)

    # Hard negatives: images where f13_ema fires high on t_strong or t_reveal (while t_nude < 0.60)
    existing_hard = {}
    hc_path = f"{OUT}/hard_candidates.jsonl"
    if os.path.exists(hc_path):
        for l in open(hc_path, encoding="utf-8"):
            if l.strip():
                r0 = json.loads(l)
                existing_hard[r0["id"]] = r0
    for r, p in zip(kept, P):
        w, cas, rev, mp, nud, st = [float(p[j]) for j in range(6)]
        r_out = dict(r, f13_woman=round(w, 3), f13_reveal=round(rev, 3), f13_nude=round(nud, 3), f13_strong=round(st, 3))
        if (st >= 0.25 or rev >= 0.50) and nud < 0.60:
            dst = f"{OUT}/img/{r['id']}.jpg"
            if not os.path.exists(dst):
                Image.open(r["path"]).save(dst, quality=90)
            r_out["path"] = dst
            existing_hard[r["id"]] = r_out
    hard = sorted(existing_hard.values(), key=lambda x: x["f13_strong"], reverse=True)
    with open(hc_path, "w", encoding="utf-8", newline="\n") as f:
        for r in hard:
            f.write(json.dumps(r) + "\n")

    n_w_h = sum(1 for r in hard if r["kind"] == "woman_modest")
    n_m_h = sum(1 for r in hard if r["kind"] == "man_dressed")
    print(f"TOTAL MINED HARD CANDIDATES: {len(hard)} ({n_w_h} woman_modest, {n_m_h} man_dressed) -> {OUT}/img", flush=True)
    print(f"  f13_strong >= 0.35: {sum(1 for r in hard if r['f13_strong'] >= 0.35)}", flush=True)
    print(f"  f13_strong >= 0.50: {sum(1 for r in hard if r['f13_strong'] >= 0.50)}", flush=True)


if __name__ == "__main__":
    main()
