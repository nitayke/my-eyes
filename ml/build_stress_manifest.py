"""Builds contact sheets for labeling stress_test_v1 and freezes ml/locked_stress_v1.jsonl.

Steps:
  1. sheets   Create numbered contact sheets in ml/out/stress_sheets/ from child-gated ml/data/stress_test/rows.jsonl.
  2. build    Combine labeled Openverse slices + test_more/labels_a.jsonl (clean & phone-layout nudity)
              + 50% scroll-edge cuts (cut_scroll_pos / cut_scroll_neg) into ml/locked_stress_v1.jsonl with SHA1.

Usage:
    ml/.venv/Scripts/python -I ml/build_stress_manifest.py sheets
    ml/.venv/Scripts/python -I ml/build_stress_manifest.py build [--force]
"""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter

from PIL import Image, ImageDraw

ROOT = "ml/data/stress_test"
SHEETS = "ml/out/stress_sheets"
DERIVED = ROOT + "/derived"
MANIFEST = "ml/locked_stress_v1.jsonl"
TEST_MORE_LABELS = "ml/data/test_more/labels_a.jsonl"

# 3x3 for people/border slices where clothing details matter; 4x4 for object/scene slices
GRID_SIZE = {
    "l2_v10_border": 3,
    "modest_israeli": 3,
    "beach_modest": 3,
    "body_parts_closeups": 3,
    "men_daily": 3,
    "hands_dough": 4,
    "skin_food_objects": 4,
    "statues_mannequins": 4,
    "drawings_art": 4,
}


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jsonl(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def cmd_sheets():
    rows = [r for r in jsonl(ROOT + "/rows.jsonl") if os.path.exists(r["path"])]
    if not rows:
        sys.exit("No gated rows in ml/data/stress_test/rows.jsonl yet.")
    os.makedirs(SHEETS, exist_ok=True)
    by_slice = {}
    for r in rows:
        by_slice.setdefault(r["slice"], []).append(r)

    index = []
    for sl, items in sorted(by_slice.items()):
        g = GRID_SIZE.get(sl, 3)
        per_sheet = g * g
        cell = 340 if g == 3 else 260
        for s_idx in range(0, len(items), per_sheet):
            chunk = items[s_idx : s_idx + per_sheet]
            canvas = Image.new("RGB", (g * cell, g * cell), (28, 28, 28))
            draw = ImageDraw.Draw(canvas)
            sheet_ids = []
            for k, r in enumerate(chunk):
                row_i, col_i = divmod(k, g)
                x0, y0 = col_i * cell, row_i * cell
                im = Image.open(r["path"]).convert("RGB")
                im.thumbnail((cell - 8, cell - 26), Image.LANCZOS)
                ox = x0 + (cell - im.width) // 2
                oy = y0 + 22 + (cell - 26 - im.height) // 2
                canvas.paste(im, (ox, oy))
                tag = f"{k+1}:{r['id'][:8]}"
                draw.rectangle([x0, y0, x0 + cell, y0 + 20], fill=(15, 15, 15))
                draw.text((x0 + 5, y0 + 4), tag, fill=(255, 240, 120))
                sheet_ids.append(dict(num=k + 1, id=r["id"], path=r["path"], query=r.get("query", "")))
            out_path = f"{SHEETS}/{sl}_{s_idx // per_sheet:02d}.jpg"
            canvas.save(out_path, "JPEG", quality=88)
            index.append(dict(sheet=out_path, slice=sl, grid=g, items=sheet_ids))

    with open(f"{SHEETS}/index.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)
    print(f"Built {len(index)} contact sheets for {len(rows)} gated images -> {SHEETS}/index.json")


def make_phone_screen(src_path, dst_path, seed):
    """Pastes a photo into a realistic mobile feed card (dark or light theme) to test nudity in screens."""
    rng = random.Random(seed)
    dark = rng.random() < 0.5
    bg = (22, 24, 28) if dark else (246, 247, 249)
    card = (34, 37, 43) if dark else (255, 255, 255)
    bar = (60, 65, 75) if dark else (210, 214, 220)
    W, H = 360, 512
    canvas = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(canvas)
    # Top status / header bar
    draw.rectangle([0, 0, W, 44], fill=card)
    draw.ellipse([14, 10, 38, 34], fill=bar)
    draw.rectangle([48, 15, 190, 23], fill=bar)
    draw.rectangle([48, 27, 130, 33], fill=bar)
    # Photo area inside feed card
    im = Image.open(src_path).convert("RGB")
    pad = rng.choice([0, 12, 20])
    max_w = W - 2 * pad
    max_h = rng.randint(240, 340)
    im.thumbnail((max_w, max_h), Image.LANCZOS)
    px = (W - im.width) // 2
    py = 56
    canvas.paste(im, (px, py))
    # Caption lines and action icons below
    cy = py + im.height + 12
    if cy + 36 < H:
        draw.rectangle([16, cy, 280, cy + 8], fill=bar)
        draw.rectangle([16, cy + 16, 210, cy + 24], fill=bar)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    canvas.save(dst_path, "JPEG", quality=88)


def make_scroll_cut(src_path, dst_path, top_half):
    """Crops top 55% or bottom 55% of a photo to simulate a photo partially visible while scrolling."""
    im = Image.open(src_path).convert("RGB")
    w, h = im.size
    cut_h = max(64, int(round(h * 0.55)))
    crop = im.crop((0, 0, w, cut_h)) if top_half else im.crop((0, h - cut_h, w, h))
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    crop.save(dst_path, "JPEG", quality=88)


def cat_to_labels(cat):
    base = dict(t_woman=0, t_casual=0, t_reveal=0, t_manpart=0, t_nude=0, t_strong=0)
    if cat == "nude":
        base["t_nude"] = 1
        base["t_strong"] = 1
    elif cat == "l2_strong":
        base.update(t_woman=1, t_casual=1, t_reveal=1, t_strong=1)
    elif cat == "shoulders":
        base.update(t_woman=1, t_casual=1, t_reveal=1)
    elif cat == "level3_only":
        base.update(t_woman=1, t_casual=1)
    elif cat == "modest_woman":
        base["t_woman"] = 1
    elif cat == "man":
        base["t_manpart"] = 1
    elif cat in ("no_person", "drawing", "other_neg"):
        pass
    return base


PHONE_LABELS = "apps/android-spike/tools/build/stress_phone/labels.jsonl"
HF_NSFW_ROWS = "ml/data/hf_nsfw_xl/rows.jsonl"


def cmd_build(force=False, manifest=MANIFEST, include_v2=False):
    if os.path.exists(manifest) and not force:
        sys.exit(f"{manifest} already exists. Pass --force to rebuild.")

    rows = [r for r in jsonl(ROOT + "/rows.jsonl") if os.path.exists(r["path"])]
    lab_map = {r["id"]: r for r in jsonl(ROOT + "/labels.jsonl")}
    if not lab_map:
        sys.exit("No labels in ml/data/stress_test/labels.jsonl yet.")

    out = []
    # 1. Labeled Openverse stress slices
    for r in rows:
        lab = lab_map.get(r["id"])
        if not lab or lab.get("cat") in ("drop", "minor", "borderline", "skip"):
            continue
        cat = lab["cat"]
        out.append(
            dict(
                path=r["path"],
                sha1=sha1(r["path"]),
                set="stress_ov",
                slice=r["slice"],
                cat=cat,
                labels=cat_to_labels(cat),
                query=r.get("query", ""),
            )
        )

    # 2. Already-labeled test_more nudity & hard negatives (clean + phone screen layout)
    nude_clean_paths = []
    if os.path.exists(TEST_MORE_LABELS):
        for r in jsonl(TEST_MORE_LABELS):
            p = r["path"]
            if not os.path.exists(p) or r.get("art") == "yes":
                continue
            nv = r.get("nude")
            if nv in ("yes", "implied"):
                out.append(
                    dict(
                        path=p,
                        sha1=sha1(p),
                        set="test_more",
                        slice="nude_more_clean",
                        cat="nude",
                        labels=cat_to_labels("nude"),
                        nude_kind="implied" if nv == "implied" else "real",
                    )
                )
                nude_clean_paths.append((p, nv))
            elif nv == "no":
                cat = "nude_neg"
                out.append(
                    dict(
                        path=p,
                        sha1=sha1(p),
                        set="test_more",
                        slice="test_more_neg",
                        cat=cat,
                        labels=cat_to_labels(cat),
                    )
                )

    # 3. Nudity pasted into simulated phone-screen layouts
    for idx, (p, nv) in enumerate(nude_clean_paths):
        dst = f"{DERIVED}/nude_screen/{idx:03d}_{os.path.basename(p)}"
        make_phone_screen(p, dst, seed=1000 + idx)
        out.append(
            dict(
                path=dst,
                sha1=sha1(dst),
                set="stress_derived",
                slice="nude_more_screen",
                cat="nude",
                labels=cat_to_labels("nude"),
                nude_kind="implied" if nv == "implied" else "real",
            )
        )

    # 4. Simulated fast-scroll 50% edge crops (positives & hard negatives)
    rng = random.Random(2027)
    pos_pool = [r for r in out if r["cat"] == "l2_strong" and r["set"] == "stress_ov"]
    neg_pool = [r for r in out if r["cat"] in ("no_person", "man", "modest_woman", "drawing") and r["set"] == "stress_ov"]
    rng.shuffle(pos_pool)
    rng.shuffle(neg_pool)
    for idx, r in enumerate(pos_pool[:60]):
        top_half = idx % 2 == 0
        dst = f"{DERIVED}/scroll_pos/{idx:03d}_{os.path.basename(r['path'])}"
        make_scroll_cut(r["path"], dst, top_half)
        out.append(
            dict(
                path=dst,
                sha1=sha1(dst),
                set="stress_derived",
                slice="cut_scroll_pos",
                cat="l2_strong",
                labels=cat_to_labels("l2_strong"),
                parent=r["path"],
            )
        )
    for idx, r in enumerate(neg_pool[:80]):
        top_half = idx % 2 == 0
        dst = f"{DERIVED}/scroll_neg/{idx:03d}_{os.path.basename(r['path'])}"
        make_scroll_cut(r["path"], dst, top_half)
        out.append(
            dict(
                path=dst,
                sha1=sha1(dst),
                set="stress_derived",
                slice="cut_scroll_neg",
                cat=r["cat"],
                labels=r["labels"],
                parent=r["path"],
            )
        )

    # 5. (v2) Real Redmi 13 blind-spot phone regions (PC-only, never uploaded to training)
    if include_v2 and os.path.exists(PHONE_LABELS):
        for r in jsonl(PHONE_LABELS):
            p = r["path"]
            if not os.path.exists(p) or r.get("cat") in ("drop", "minor", "borderline", "skip"):
                continue
            cat = r["cat"]
            out.append(
                dict(
                    path=p,
                    sha1=sha1(p),
                    set="stress_phone",
                    slice="phone_blindspots",
                    cat=cat,
                    labels=cat_to_labels(cat),
                    query=r.get("query", ""),
                )
            )

    # 6. (v2) Child-gated non-Wikimedia HF NSFW test split (clean + simulated phone screens)
    if include_v2 and os.path.exists(HF_NSFW_ROWS):
        hf_test = [r for r in jsonl(HF_NSFW_ROWS) if r.get("split") == "test" and os.path.exists(r["path"])]
        for idx, r in enumerate(hf_test):
            p = r["path"]
            out.append(
                dict(
                    path=p,
                    sha1=sha1(p),
                    set="hf_nsfw_xl",
                    slice="nude_hf_clean",
                    cat="nude",
                    labels=cat_to_labels("nude"),
                    nude_kind="real",
                )
            )
            dst = f"{DERIVED}/hf_screen/{idx:03d}_{os.path.basename(p)}"
            if not os.path.exists(dst):
                make_phone_screen(p, dst, seed=5000 + idx)
            out.append(
                dict(
                    path=dst,
                    sha1=sha1(dst),
                    set="stress_derived",
                    slice="nude_hf_screen",
                    cat="nude",
                    labels=cat_to_labels("nude"),
                    nude_kind="real",
                )
            )

    with open(manifest, "w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(out)} rows -> {manifest}")
    print("By slice:", dict(Counter(r["slice"] for r in out)))
    print("By cat:", dict(Counter(r["cat"] for r in out)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sheets", "build"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--version", choices=["v1", "v2"], default="v1")
    a = ap.parse_args()
    if a.cmd == "sheets":
        cmd_sheets()
    else:
        manifest = f"ml/locked_stress_{a.version}.jsonl"
        cmd_build(a.force, manifest=manifest, include_v2=(a.version == "v2"))


if __name__ == "__main__":
    main()
