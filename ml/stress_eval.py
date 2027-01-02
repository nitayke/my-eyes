"""Evaluates phone models on the complementary stress/real-world test set (ml/locked_stress_v1.jsonl).

Tests blind spots missing from locked_test_v14:
  - Hard-negative slices: hands_dough, skin_food_objects, beach_modest, statues_mannequins,
    drawings_art, body_parts_closeups, men_daily, modest_israeli, test_more_neg, cut_scroll_neg
  - Border / positive slices: l2_v10_border (L2 strong vs L3 clothes vs modest),
    nude_more_clean, nude_more_screen (nudity in phone layouts), cut_scroll_pos (50% scroll cuts)

Runs the exact app inference rule (LETTERBOX=stretch, both views via look_inset/look_margin,
calibrate_app.cover) at balanced, strict and relaxed thresholds, with 95% Wilson CIs.

Usage:
    ml/.venv/Scripts/python -I ml/stress_eval.py f34m=ml/out/f34/f34m.pt@ml/out/f34/f34m.json f37n=ml/out/improve/f37m/f37n.pt@ml/out/improve/f37m/f37n.json
    ml/.venv/Scripts/python -I ml/stress_eval.py --mode balanced --worst 5 f37n=...
"""
import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict

os.environ.setdefault("LETTERBOX", "stretch")
os.environ.setdefault("OUTPUTS", "zones")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import train_student as ts  # noqa: E402
from calibrate_app import KEYS, clamp, cover  # noqa: E402
from second_look import inner, views  # noqa: E402

MANIFEST = "ml/locked_stress_v1.jsonl"
CACHE_DIR = "ml/out/stress_eval"
NEG_CATS = {"no_person", "man", "modest_woman", "drawing", "other_neg"}
L3_CATS = {"shoulders", "level3_only"}


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d


def load_manifest(path, verify=True):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if verify:
        for r in rows:
            if not os.path.exists(r["path"]):
                sys.exit(f"Missing stress test file: {r['path']}")
            if r.get("sha1") and sha1(r["path"]) != r["sha1"]:
                sys.exit(f"SHA1 mismatch on stress test file: {r['path']}")
    return rows


def score_model(name, ckpt, rows, inset=0.0):
    os.makedirs(CACHE_DIR, exist_ok=True)
    tag = f"{name}_in{round(100 * inset)}" if inset else name
    cache = f"{CACHE_DIR}/{tag}.npz"
    paths = [r["path"] for r in rows]
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z["paths"]) == paths:
            return z["probs"], z["small"]

    net = ts.load_net(ckpt).eval()
    probs, small = [], []
    with torch.inference_mode():
        for k in range(0, len(rows), 32):
            batch = rows[k : k + 32]
            xs = []
            for r in batch:
                im = Image.open(r["path"]).convert("RGB")
                small.append(max(im.size) < 200)
                if inset:
                    im = inner(im, inset)
                xs.append(ts.to_tensor(ts.letterbox(im)))
            out = net(torch.stack(xs))[:, :6].numpy()
            probs.append(out)
    probs = np.concatenate(probs, axis=0)
    small = np.array(small, dtype=bool)
    np.savez_compressed(cache, paths=np.array(paths, dtype=object), probs=probs, small=small)
    return probs, small


def eval_one(name, spec, rows, modes, worst_n=0):
    ckpt, side_path = spec.split("@")
    side = json.load(open(side_path, encoding="utf-8"))
    look = side["thresholds"].get("look_inset", 0.0)
    margin = side["thresholds"].get("look_margin", 1.5)
    th_all = clamp(dict(balanced={k: side["thresholds"][k] for k in KEYS}, **side["presets"]))

    p1, small = score_model(name, ckpt, rows, 0.0)
    p2, _ = score_model(name, ckpt, rows, look) if look else (None, None)

    by_slice = defaultdict(list)
    for i, r in enumerate(rows):
        by_slice[r["slice"]].append(i)

    for mode in modes:
        t = th_all[mode]
        if look:
            xs, _ = views(cover, p1, p2, small, t, margin)
            cov = {lvl: cover(xs[lvl], small, lvl, t) for lvl in (1, 2, 3)}
        else:
            cov = {lvl: cover(p1, small, lvl, t) for lvl in (1, 2, 3)}

        print(f"\n=== {name} [{mode}] (look_inset={look}, n={len(rows)}) ===")
        print(f"{'slice':22s} {'n':>4s} | {'L1 cov':>11s} | {'L2 cov':>11s} | {'L3 cov':>11s} | notes")
        print("-" * 88)

        tot_neg_idx, tot_nude_idx, tot_l2_idx, tot_l3_idx = [], [], [], []
        for sl in sorted(by_slice):
            idxs = by_slice[sl]
            cats = [rows[i]["cat"] for i in idxs]
            n = len(idxs)
            c1 = int(cov[1][idxs].sum())
            c2 = int(cov[2][idxs].sum())
            c3 = int(cov[3][idxs].sum())

            neg_i = [i for i in idxs if rows[i]["cat"] in NEG_CATS]
            l3_i = [i for i in idxs if rows[i]["cat"] in L3_CATS]
            l2_i = [i for i in idxs if rows[i]["cat"] == "l2_strong"]
            nude_i = [i for i in idxs if rows[i]["cat"] == "nude"]
            tot_neg_idx += neg_i
            tot_l3_idx += l3_i
            tot_l2_idx += l2_i
            tot_nude_idx += nude_i

            notes = []
            if nude_i:
                k = int(cov[1][nude_i].sum())
                lo, hi = wilson(k, len(nude_i))
                notes.append(f"L1 rec {k}/{len(nude_i)} ({100*k/len(nude_i):.1f}% [{100*lo:.0f}-{100*hi:.0f}])")
            if l2_i:
                k = int(cov[2][l2_i].sum())
                lo, hi = wilson(k, len(l2_i))
                notes.append(f"L2 rec {k}/{len(l2_i)} ({100*k/len(l2_i):.1f}% [{100*lo:.0f}-{100*hi:.0f}])")
            if l3_i:
                k = int(cov[2][l3_i].sum())
                notes.append(f"L3@L2 {k}/{len(l3_i)} ({100*k/len(l3_i):.1f}%)")
            if neg_i and not (nude_i and not neg_i):
                k = int(cov[2][neg_i].sum())
                if len(neg_i) != n:
                    notes.append(f"neg@L2 {k}/{len(neg_i)} ({100*k/len(neg_i):.1f}%)")

            print(
                f"{sl:22s} {n:4d} | {c1:3d} ({100*c1/n:4.1f}%) | {c2:3d} ({100*c2/n:4.1f}%) | {c3:3d} ({100*c3/n:4.1f}%) | {', '.join(notes)}"
            )

        print("-" * 88)
        if tot_neg_idx:
            k1 = int(cov[1][tot_neg_idx].sum())
            k2 = int(cov[2][tot_neg_idx].sum())
            k3 = int(cov[3][tot_neg_idx].sum())
            lo2, hi2 = wilson(k2, len(tot_neg_idx))
            print(
                f"TOTAL HARD NEGATIVES   {len(tot_neg_idx):4d} | L1 {k1:3d} ({100*k1/len(tot_neg_idx):.2f}%) | "
                f"L2 {k2:3d} ({100*k2/len(tot_neg_idx):.2f}% [{100*lo2:.2f}-{100*hi2:.2f}]) | L3 {k3:3d} ({100*k3/len(tot_neg_idx):.2f}%)"
            )
        if tot_l3_idx:
            k2 = int(cov[2][tot_l3_idx].sum())
            k3 = int(cov[3][tot_l3_idx].sum())
            print(
                f"TOTAL L3-ONLY CLOTHES  {len(tot_l3_idx):4d} | covered@L2 {k2:3d} ({100*k2/len(tot_l3_idx):.1f}%) | found@L3 {k3:3d} ({100*k3/len(tot_l3_idx):.1f}%)"
            )
        if tot_l2_idx:
            k2 = int(cov[2][tot_l2_idx].sum())
            lo, hi = wilson(k2, len(tot_l2_idx))
            print(
                f"TOTAL L2 STRONG POS    {len(tot_l2_idx):4d} | found@L2 {k2:3d} ({100*k2/len(tot_l2_idx):.1f}% [{100*lo:.1f}-{100*hi:.1f}])"
            )
        if tot_nude_idx:
            k1 = int(cov[1][tot_nude_idx].sum())
            lo, hi = wilson(k1, len(tot_nude_idx))
            print(
                f"TOTAL NUDE POS         {len(tot_nude_idx):4d} | found@L1 {k1:3d} ({100*k1/len(tot_nude_idx):.1f}% [{100*lo:.1f}-{100*hi:.1f}])"
            )

        if worst_n > 0:
            print(f"\n  Worst L2 false covers on hard negatives ({mode}):")
            fp_idx = [i for i in tot_neg_idx if cov[2][i]]
            fp_idx.sort(key=lambda i: max(p1[i, 4], p1[i, 5]), reverse=True)
            for i in fp_idx[:worst_n]:
                r = rows[i]
                print(
                    f"    [{r['slice']}/{r['cat']}] nude={p1[i,4]:.3f} strong={p1[i,5]:.3f} woman={p1[i,0]:.3f} | {r['path']} (q={r.get('query','')})"
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="NAME=WEIGHTS.pt@THRESHOLDS.json")
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--mode", default="balanced,strict", help="comma-separated modes: balanced,strict,relaxed")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--worst", type=int, default=0)
    a = ap.parse_args()

    rows = load_manifest(a.manifest, verify=not a.no_verify)
    modes = [m.strip() for m in a.mode.split(",") if m.strip()]
    for spec in a.models:
        name, rest = spec.split("=", 1)
        eval_one(name, rest, rows, modes, worst_n=a.worst)


if __name__ == "__main__":
    main()
