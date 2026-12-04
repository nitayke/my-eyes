"""Score the labeled phone regions (ml/phone_label_set.py + agent labels per docs/labeling-guide.md) with
students and teachers; report L1/L2/L3 recall and false covers at the app thresholds and AUC.

    ml/.venv/Scripts/python ml/phone_label_eval.py apps/android-spike/tools/build/label_set
"""
import glob, json, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levels import targets  # noqa: E402
from phone_eval import student, teacher  # noqa: E402

D = sys.argv[1]
H = {}
for p in sorted(glob.glob(f"{D}/labels_haiku_batch*.jsonl")):
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); H[r["id"]] = r
rows = []
for i, a in H.items():
    t = targets(a)
    if t is None and a.get("unreadable") and a.get("woman_visible", "none") == "none" and not a.get("man_visible"):
        t = dict(t_woman=0, t_casual=0, t_reveal=0, t_manpart=0, t_nude=0, t_strong=0)  # UI/text only
    if t is not None:
        rows.append((i, t))
th = json.load(open("apps/android-spike/app/src/main/assets/modesty_320.json"))["thresholds"]
models = {}  # NAME=ckpt (student) or NAME=teacher:ckpt on the command line
extra = [a for a in sys.argv[2:]]
for e in extra:
    k, v = e.split("=", 1)
    models[k] = teacher(v[8:]) if v.startswith("teacher:") else student(v)
y = {t: np.array([r[1][t] for r in rows]) for t in rows[0][1]}
def auc(s, yy):
    yy = yy.astype(bool)
    if yy.all() or (~yy).all(): return float("nan")
    r = np.empty(len(s)); r[np.argsort(s)] = np.arange(1, len(s) + 1)
    return (r[yy].sum() - yy.sum() * (yy.sum() + 1) / 2) / (yy.sum() * (~yy).sum())
print(f"{len(rows)} regions | L2 pos {int(y['t_reveal'].sum())} L3 pos {int(y['t_casual'].sum())} women {int(y['t_woman'].sum())} nude {int(y['t_nude'].sum())}")
for name, f in models.items():
    S = np.array([f(Image.open(f"{D}/img/{i}.jpg").convert("RGB")) for i, _ in rows])
    s2 = np.maximum(S[:, 2], S[:, 4])
    y2 = y["t_reveal"].astype(bool)
    cov2 = (s2 >= th["t_reveal"]) | (S[:, 1] >= th["t_casual_at_l2"]) | (S[:, 4] >= th["t_nude"])
    cov3 = cov2 | (S[:, 1] >= th["t_casual"])
    y3 = y["t_casual"].astype(bool)
    ann = (~y2) & ((y["t_woman"] == 0) | (y["t_casual"] == 0))  # no woman or a modest woman
    print(f"{name:4s} L2 AUC {auc(s2, y2):.3f} | app thr: L2 recall {cov2[y2].mean():.0%} annoying covers {cov2[ann].mean():.0%} "
          f"| L3 recall {cov3[y3].mean():.0%} covers on no-woman {cov3[y['t_woman'] == 0].mean():.0%} | nude>thr on non-nude {(S[:, 4] >= th['t_nude'])[y['t_nude'] == 0].mean():.0%}")
