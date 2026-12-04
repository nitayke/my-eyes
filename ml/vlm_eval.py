"""Paired comparison of teacher candidates on the same test rows (spec 2.3.4 product metrics).

    ml/.venv/Scripts/python ml/vlm_eval.py [--vlm vlm_scores.json] [--ft ft_scores_eK.json ...] [--scores NAME=x.json ...]

Baseline: the local SigLIP-base linear teacher (ml/teacher.py heads on all data), whole region and
max(whole, 4 tiles) (tile embeddings: ml/out/emb_test_tiles.npz). Each candidate is compared on the
rows both have scores for: L2 AUC with a paired bootstrap CI of the gain, and "annoying" covers
(no woman / modest woman) at 95/98% L2 recall; L1 AUC and false covers on the nudity labels.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS, build, feed_test, nude_test  # noqa: E402
from exp0_eval import auc  # noqa: E402


def baseline(test):
    from teacher import fit, load_cache, predict
    cache = load_cache()
    rows = [r for r in build() if r["path"] in cache]
    heads = fit(rows, np.stack([cache[r["path"]] for r in rows]))
    keep = [r for r in test if r["path"] in cache]
    p = predict(heads, np.stack([cache[r["path"]] for r in keep]))
    whole = {r["path"]: np.array([p[t][i] for t in TARGETS]) for i, r in enumerate(keep)}
    tiled = {}
    if os.path.exists("ml/out/emb_test_tiles.npz"):
        z = np.load("ml/out/emb_test_tiles.npz")
        e = z["emb"]
        pt = predict(heads, e.reshape(-1, e.shape[-1]))
        arr = np.stack([pt[t] for t in TARGETS], 1).reshape(len(e), 4, len(TARGETS))
        for k, path in enumerate(z["paths"].tolist()):
            if path in whole:
                tiled[path] = np.maximum(whole[path], arr[k].max(0))
    return {"base whole": whole, "base tiles": tiled}


def from_vlm(path):
    d = json.load(open(path))
    order = ["woman", "casual", "reveal", "manpart", "nude"]
    return {f"VLM {d['model'].split('/')[-1]}": {p: np.array([s[k] for k in order]) for p, s in d["scores"].items()}}


def from_ft(path):
    d = json.load(open(path))
    tag = os.path.basename(path).replace("ft_scores_", "").replace(".json", "")
    return {f"ft {tag} whole": {p: np.array(v["whole"]) for p, v in d.items()},
            f"ft {tag} tiles": {p: np.maximum(np.array(v["whole"]), np.array(v["tiles"]).max(0)) for p, v in d.items()}}


def from_scores(spec):
    name, path = spec.split("=", 1)
    return {name: {p: np.array(v) for p, v in json.load(open(path)).items()}}


def metrics(S, rows):
    g = lambda t: np.array([np.nan if r.get(t) is None else r[t] for r in rows], float)  # noqa: E731
    nt = np.array(["/nude_test/" in r["path"] for r in rows])
    y2 = np.fmax(g("t_reveal"), g("t_nude"))
    s2 = np.maximum(S[:, 2], S[:, 4])
    m2 = ~np.isnan(y2) & ~nt
    ann = m2 & (y2 == 0) & ((g("t_woman") == 0) | ((g("t_woman") == 1) & (g("t_casual") != 1)))
    out = {"L2 auc": auc(s2[m2], y2[m2])}
    for rec in (.95, .98):
        pos = np.sort(s2[m2 & (y2 > 0)])
        thr = pos[int(np.floor((1 - rec) * len(pos) + 1e-9))]
        out[f"annoying@{rec:.0%}"] = float((s2[ann] >= thr).mean())
    y1 = g("t_nude")
    m1 = ~np.isnan(y1)
    out["L1 auc"] = auc(S[m1, 4], y1[m1])
    pos = np.sort(S[m1 & (y1 > 0), 4])
    out["L1 fp@98"] = float((S[m1 & (y1 == 0), 4] >= pos[int(np.floor(.02 * len(pos) + 1e-9))]).mean())
    for j, t in enumerate(TARGETS[:S.shape[1]]):
        mt = ~np.isnan(g(t)) & ~nt
        out[t[2:]] = auc(S[mt, j], g(t)[mt])
    return out, s2, y2, m2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", default=None)
    ap.add_argument("--ft", nargs="*", default=[])
    ap.add_argument("--scores", nargs="*", default=[], help="NAME=path.json with {path: [5 targets]}")
    a = ap.parse_args()
    test = feed_test() + nude_test()
    cands = baseline(test)
    if a.vlm:
        cands.update(from_vlm(a.vlm))
    for f in a.ft:
        cands.update(from_ft(f))
    for f in a.scores:
        cands.update(from_scores(f))
    # paired: rows every candidate has (tiles only exist for feed/web rows, so L1 uses its own rows)
    common = [r for r in test if all(r["path"] in c for k, c in cands.items() if k != "base tiles")]
    print(f"common test rows {len(common)} (of {len(test)})")
    ref_name = "base whole"
    ref = np.stack([cands[ref_name][r["path"]] for r in common])
    _, s_ref, y2, m2 = metrics(ref, common)
    rng = np.random.default_rng(0)
    idx = np.where(m2)[0]
    boots = [rng.choice(idx, len(idx)) for _ in range(500)]
    for name, c in cands.items():
        rows = [r for r in common if r["path"] in c]
        S = np.stack([c[r["path"]] for r in rows])
        o, s2, yy, mm = metrics(S, rows)
        gain = ""
        if len(rows) == len(common) and name != ref_name:
            d = [auc(s2[b], y2[b]) - auc(s_ref[b], y2[b]) for b in boots if 0 < y2[b].sum() < len(b)]
            gain = f" | L2 gain vs base whole {np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f},{np.percentile(d, 97.5):+.3f}]"
        print(f"{name:24s} n={len(rows):4d} L2 AUC {o['L2 auc']:.3f} annoying@95 {o['annoying@95%']:.0%} "
              f"@98 {o['annoying@98%']:.0%} | L1 AUC {o['L1 auc']:.3f} fp@98 {o['L1 fp@98']:.0%} | "
              + " ".join(f"{t[2:]} {o[t[2:]]:.3f}" for t in TARGETS if t[2:] in o) + gain)


if __name__ == "__main__":
    main()
