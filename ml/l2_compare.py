"""Level 2 of two phone models on the locked phone regions, as a user of level 2 sees it: also the clothing of level 3 only (bare shoulders, one bare region) that level 2 covers for nothing (the number of
judge_student.sh leaves it out). Paired: the same rows, a bootstrap over them. Needs the features that ml/judge_student.sh wrote (locked.npz and locked_inner12.npz: the two views of the app). No pictures are read.
TEST=v12 for the old labels (guide v9); v13 and v14 (the default: without ten rows that may show a minor) follow guide v10. Rows are matched by path, so features of an older version serve too.

    ml/.venv/Scripts/python ml/l2_compare.py A=WEIGHTS.pt@SIDE.json@FEATS_DIR B=...      # B is measured against A
"""
import json
import os
import sys

import numpy as np
import torch

sig, lg = lambda v: 1 / (1 + np.exp(-v)), lambda p: np.log(p / (1 - p))
W, C, V, M, N, G = range(6)
R = [json.loads(v) for v in open(f"ml/locked_test_{os.environ.get('TEST', 'v14')}.jsonl", encoding="utf-8")]
cat, sets = np.array([r["cat"] for r in R]), np.array([r["set"] for r in R])
S = np.isin(sets, ["phone", "phone4", "feed", "domain_gap"]) & np.array([not r.get("slice") for r in R])
P, L3 = S & (cat == "l2_strong"), S & np.isin(cat, ["shoulders", "level3_only"])
KINDS = ("man", "modest_woman", "no_person", "nude_neg")
NEG, NUDE = S & np.isin(cat, KINDS), np.array([r["labels"].get("t_nude") == 1 for r in R])


def model(v):
    name, rest = v.split("=", 1)
    pt, side, feats = rest.split("@")
    d = {k: q.float().numpy() for k, q in torch.load(pt, map_location="cpu").items() if k.startswith("head.")}
    out = []
    for f in ("locked.npz", "locked_inner12.npz"):
        q = np.load(f"{feats}/{f}")
        at_row = {str(p).replace("\\", "/"): i for i, p in enumerate(q["paths"] if "paths" in q else np.load(f"{feats}/locked.npz")["paths"])}
        h = q["h"][[at_row[r["path"].replace("\\", "/")] for r in R]].astype("f4") @ d["head.0.weight"].T + d["head.0.bias"]
        h = h * np.clip(h + 3, 0, 6) / 6
        out.append(sig((h @ d["head.3.weight"].T + d["head.3.bias"]).astype("f8")))
    assert len(out[0]) == len(R), (name, len(out[0]), len(R))
    j = json.load(open(side, encoding="utf-8"))
    return name, sig((lg(np.clip(out[0], 1e-6, 1 - 1e-6)) + lg(np.clip(out[1], 1e-6, 1 - 1e-6))) / 2), j


def rule(s, t):
    woman = s[:, W] >= t["t_woman_seen"]
    return np.where(woman, s[:, N] >= t["t_nude_l2"], s[:, N] >= t["t_nude_no_woman_l2"]) | (woman & (s[:, G] >= t["t_strong"]))


def at(s, t, share, rows):
    """The model with its bar for `strong` moved so that this share of the level-2 rows is found (the other bars stay)."""
    rest = rule(s, dict(t, t_strong=9.0))
    g = np.where(rest, 9.0, np.where(s[:, W] >= t["t_woman_seen"], s[:, G], 0.0))
    return g >= np.quantile(g[rows], 1 - share)


a, b = (model(v) for v in sys.argv[1:3])
for setting in ("relaxed", "balanced", "strict"):
    for name, s, j in (a, b):
        k = rule(s, {**j["thresholds"], **j["presets"].get(setting, {})})
        print(f"{setting:9s}{name:6s} found {int(k[P].sum())}/{int(P.sum())}, nude (all sets) {int(k[NUDE].sum())}/{int(NUDE.sum())}; needless {int(k[NEG].sum())}/{int(NEG.sum())}", {c: int((k & S & (cat == c)).sum()) for c in KINDS},
              f"level-3 clothing {int(k[L3].sum())}/{int(L3.sum())}; together {int(k[NEG | L3].sum())}/{int((NEG | L3).sum())} = {k[NEG | L3].mean():.2%}")
rng, idx = np.random.default_rng(0), [np.flatnonzero(v) for v in (P, NEG, L3)]
for share in (.88, .91, .95, .97):
    base = [at(s, j["thresholds"], share, idx[0]) for _, s, j in (a, b)]
    text = [f"{n} needless {int(k[NEG].sum())} level-3 clothing {int(k[L3].sum())}" for (n, _, _), k in zip((a, b), base)]
    d = []
    for _ in range(1000):
        p, n, l = (rng.choice(v, len(v)) for v in idx)
        ka, kb = (at(s, j["thresholds"], share, p) for _, s, j in (a, b))
        d.append((100 * (kb[n].mean() - ka[n].mean()), 100 * (kb[l].mean() - ka[l].mean()), 100 * (np.r_[kb[n], kb[l]].mean() - np.r_[ka[n], ka[l]].mean())))
    q = np.percentile(d, [2.5, 50, 97.5], axis=0).round(2)
    print(f"at {share:.0%} found:", "; ".join(text), "| B - A in points (95%): needless", q[:, 0].tolist(), "level-3 clothing", q[:, 1].tolist(), "together", q[:, 2].tolist())
