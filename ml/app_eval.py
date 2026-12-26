"""What does a phone model cover on 135,677 regions of Android app screens, and what is it? (25 Dec 2026.) The features come from ml/kaggle_app_feats (free Kaggle job, once per trunk): every version since f30b differs
from it in the last layer only, so a new last layer is counted here in seconds. One view, no second look. The kinds come from our labels of ~2,700 of these regions (what f30b and the teachers suspected):
"not labeled" is what a new model covers and nobody has looked at yet.

    ml/.venv/Scripts/python ml/app_eval.py f30g=ml/out/f30/f30g.pt@ml/out/app_assets_061/modesty_320.json NEW=ml/out/f30/NEW.pt@ml/out/f30/NEW_320.json      # name=weights@thresholds
    ... f31=ml/out/f31/f31.pt@ml/out/f31/f31.json@ml/out/app_feats_f31/feats.npz      # a model with another trunk brings its own features (ml/kaggle_app_feats/f31)
"""
import collections
import glob
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibrate_app import cover  # noqa: E402

FEATS = "ml/out/app_feats/feats.npz"
KINDS = ("exposed", "level 3 content", "modest woman", "man", "drawn or a figure", "no person", "unknown", "not labeled")
ART = re.compile(r"drawn|drawing|cartoon|illustrat|anime|manga|statue|sculpt|painting|icon|logo|render|character|doll|toy|\bcg\b|game|avatar|sketch|silhouette")


def labels():
    """region id -> kind, from the rounds of ml/label_round.py on the app screens."""
    out = {}
    for f in glob.glob("ml/out/hard/apps*/single*/rows.json"):
        for r in json.load(open(f, encoding="utf-8")):
            seen = (r.get("seen") or "").lower()
            k = "exposed" if 1 in (r["t_strong"], r["t_nude"]) else "unknown" if r["t_strong"] is None else "level 3 content" if r["t_woman"] == 1 and (r["t_reveal"] or r["t_casual"]) else \
                "modest woman" if r["t_woman"] == 1 else "man" if re.search(r"\bm[ae]n\b|\bboys?\b|\bmale\b|player|guy", seen) and not ART.search(seen) else "drawn or a figure" if ART.search(seen) else "no person"
            out[r["path"].replace("\\", "/").split("/")[-1][:-4]] = k
    return out


def scores(h, ckpt):
    net = torch.load(ckpt, map_location="cpu")
    net = net.get("model", net)
    z = h.astype("float32") @ net["head.3.weight"][:6].float().numpy().T + net["head.3.bias"][:6].float().numpy()
    return 1 / (1 + np.exp(-z.astype(float)))


def main():
    d, lab = np.load(FEATS), labels()
    ids = [str(i) for i in d["ids"]]
    kind, feats = np.array([lab.get(i, "not labeled") for i in ids]), {FEATS: d["h"]}
    print(len(ids), "regions,", int((kind != "not labeled").sum()), "labeled:", dict(collections.Counter(kind[kind != "not labeled"])))
    none = np.zeros(len(ids), bool)
    for spec in sys.argv[1:]:
        name, rest = spec.split("=")
        ckpt, side, own = (rest.split("@") + [FEATS])[:3]
        if own not in feats:  # the same regions in the order of the first file
            e = np.load(own)
            at = {str(i): k for k, i in enumerate(e["ids"])}
            feats[own] = e["h"][[at[i] for i in ids]]
        s, j = scores(feats[own], ckpt), json.load(open(side, encoding="utf-8"))
        for level in (1, 2, 3):
            for mode in ("balanced", "strict", "relaxed"):
                c = cover(s, none, level, j["thresholds"] if mode == "balanced" else j["presets"][mode])
                n = collections.Counter(kind[c])
                print(f"{name:6s} level {level} {mode:9s}{int(c.sum()):5d} covers: " + ", ".join(f"{k} {n[k]}" for k in KINDS if n[k]))


if __name__ == "__main__":
    main()
