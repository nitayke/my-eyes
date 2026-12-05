"""Per-zone AUC of a zone model (OUTPUTS=zones: 5 levels + t_strong + levels.ZONES) on phone label sets
(guide v4 labels), and L2 recall when level 2 is computed from the zone outputs instead of t_reveal.

    ml/.venv/Scripts/python ml/zone_eval.py teacher:ml/out/ft3/ft_last.pt apps/android-spike/tools/build/label_set[,more]
    ml/.venv/Scripts/python ml/zone_eval.py ml/out/student_v6/out/best.pt@large <dirs>

Decide on these numbers only together with dev (eval_report.py); the phone set is small.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levels import ZONES, l2_kind, targets, zone_targets  # noqa: E402
from phone_eval import student, teacher  # noqa: E402

NAMES = ["t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong"] + list(ZONES)
L2Z = ["z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up"]


def auc(s, y):
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    r = np.empty(len(s))
    r[np.argsort(s)] = np.arange(1, len(s) + 1)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def load(dirs):
    rows = []
    for D in dirs:
        f = f"{D}/labels_v4.jsonl"
        if not os.path.exists(f):
            print("no labels_v4.jsonl in", D)
            continue
        for l in open(f, encoding="utf-8"):
            a = json.loads(l)
            t = targets(a)
            if t is not None:
                rows.append((f"{D}/img/{a['id']}.jpg", a, t, zone_targets(a)))
    return rows


def main():
    spec, dirs = sys.argv[1], sys.argv[2].split(",")
    f = teacher(spec[8:]) if spec.startswith("teacher:") else student(spec)
    rows = load(dirs)
    S = np.array([f(Image.open(p).convert("RGB")) for p, *_ in rows], float)
    print(f"{len(rows)} regions, model outputs {S.shape[1]}")
    if S.shape[1] < len(NAMES):
        print("not a zone model: only", S.shape[1], "outputs")
    for j, n in enumerate(NAMES[:S.shape[1]]):
        y = np.array([(t.get(n) if n.startswith("t_") else z.get(n)) for _, a, t, z in rows], float)
        m = ~np.isnan(y)
        print(f"  {n:12s} pos {int(np.nansum(y)):3d}  AUC {auc(S[m, j], y[m]):.3f}")
    if S.shape[1] >= len(NAMES):
        kind = np.array([l2_kind(a) or "" for _, a, *_ in rows])
        y2 = np.array([t["t_reveal"] for _, a, t, z in rows], bool)
        zi = [NAMES.index(z) for z in L2Z]
        zs = np.maximum(S[:, zi].max(1), S[:, 4])     # level 2 from zones (or nudity)
        lv = np.maximum(S[:, 2], S[:, 4])             # level 2 from t_reveal
        ann = ~y2 & np.array([t["t_casual"] == 0 for _, a, t, z in rows])
        for name, s in (("t_reveal", lv), ("zones max", zs)):
            for rec in (0.95, 1.0):
                thr = np.sort(s[y2])[int(np.floor((1 - rec) * y2.sum()))]
                cov = s >= thr
                print(f"  L2 from {name:9s} recall {rec:.0%}: annoying {cov[ann].mean():.0%} | strong "
                      f"{cov[kind == 'strong'].mean():.0%} shoulders {cov[kind == 'shoulders'].mean():.0%}")


if __name__ == "__main__":
    main()
