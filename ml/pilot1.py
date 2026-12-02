"""Pilot before heavy training: (1) how well Fashionpedia's mapped human labels agree with Gemini v2,
(2) does adding Fashionpedia improve feed results over Open Images alone (frozen probes).

    ml/.venv/Scripts/python ml/pilot1.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp0_eval import WOMEN, auc, logreg  # noqa: E402
from exp0_public import mnv3_feats, siglip_feats  # noqa: E402

REV = ("swimwear_or_underwear", "belly_skin", "shoulder_skin", "cleavage", "upper_thigh_skin")


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}


def fp_class(r):
    """Fashionpedia mapped attributes -> women class index, or None when unknown."""
    if r.get("gender") == "man":
        return 0
    if any(r.get(k) for k in REV):
        return 3
    if r.get("upper_arm_skin") or r.get("above_knee"):
        return 2
    if r.get("shoulder_skin") is False and r.get("upper_thigh_skin") is False \
            and r.get("upper_arm_skin") is False and r.get("above_knee") is False:
        return 1
    return None


def main():
    fp = {k: r for k, r in load("ml/data/fashionpedia/labels.jsonl").items() if not r["drop"]}
    gem = load("ml/data/fashionpedia/pilot_gemini_v2.jsonl")
    print("== Fashionpedia mapping vs Gemini v2 ==")
    for k in REV[1:] + ("upper_arm_skin", "above_knee"):
        pairs = [(fp[i][k], gem[i][k]) for i in fp if i in gem and fp[i][k] is not None and k in gem[i]]
        if pairs:
            a = np.mean([x == y for x, y in pairs])
            tp = sum(x and y for x, y in pairs); fpos = sum(x and not y for x, y in pairs)
            fneg = sum(y and not x for x, y in pairs)
            print(f"  {k:18s} n={len(pairs):3d} agree {a:.0%}  (human-only True {fpos}, Gemini-only True {fneg}, both {tp})")
    ids = [i for i in fp if fp_class(fp[i]) is not None and i in gem]
    c = np.array([fp_class(fp[i]) for i in ids])
    g = np.array([WOMEN.index(gem[i]["women"]) for i in ids])
    print(f"  class (where mapping known) n={len(ids)}: exact {np.mean(c == g):.0%}, "
          f">=revealing {np.mean((c >= 3) == (g >= 3)):.0%}, >=casual {np.mean((c >= 2) == (g >= 2)):.0%}")

    # Training pools. Open Images val: Gemini v1 classes. Fashionpedia: mapped human labels.
    oi = [r for r in load("ml/data/openimages/labels_gemini.jsonl").values() if not r.get("drop") and "women" in r]
    oi_p = [f"ml/data/openimages/img/{r['id']}.jpg" for r in oi]
    oi_y = np.array([WOMEN.index(r["women"]) for r in oi])
    fpk = [i for i in fp if fp_class(fp[i]) is not None]
    fp_p = [f"ml/data/fashionpedia/img/{i}.jpg" for i in fpk]
    fp_y = np.array([fp_class(fp[i]) for i in fpk])
    # Feed test: v2 labels where both Gemini models agree.
    a, b = load("ml/data/feed/labels_v2_gemini-3.6-flash.jsonl"), load("ml/data/feed/labels_v2_gemini-3.7-flash.jsonl")
    fid = sorted(i for i in a if i in b and a[i].get("women") == b[i].get("women"))
    fe_p = [f"ml/data/feed/img/{i}.jpg" for i in fid]
    fe_y = np.array([WOMEN.index(a[i]["women"]) for i in fid])
    print(f"\ntrain: OI {len(oi)}, Fashionpedia {len(fpk)}; feed test {len(fid)} (consensus)")

    feats = {}
    for name, fn in (("siglip", lambda p: siglip_feats(p, "google/siglip-base-patch16-224")[0]),
                     ("mnv3s@320", lambda p: mnv3_feats(p, 320))):
        feats[name] = (fn(oi_p), fn(fp_p), fn(fe_p))
    print(f"{'feed AUC':24s} " + " ".join(f"{n + ' ' + t:>22s}" for n in feats for t in ("OI", "OI+FP")))
    for k, lvl in ((2, "level 3 (>=casual)"), (3, "level 2 (>=revealing)")):
        row = []
        for xo, xf, xt in feats.values():
            for x, y in ((xo, oi_y), (np.concatenate([xo, xf]), np.concatenate([oi_y, fp_y]))):
                yy = (y >= k).astype(float)
                mu, sd = x.mean(0), x.std(0) + 1e-6
                w, bb = logreg((x - mu) / sd, yy, l2=5.0, iters=800, lr=0.3)
                row.append(auc(((xt - mu) / sd) @ w + bb, (fe_y >= k).astype(float)))
        print(f"{lvl:24s} " + " ".join(f"{v:22.2f}" for v in row) + f"   (feed pos {(fe_y >= k).sum()})")


if __name__ == "__main__":
    main()
