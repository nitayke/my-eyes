"""Score the labeled phone regions (ml/phone_label_set.py + agent labels per docs/labeling-guide.md) with
students and teachers; report L1/L2/L3 recall and false covers at the app thresholds and AUC.

    ml/.venv/Scripts/python ml/phone_label_eval.py apps/android-spike/tools/build/label_set[,<more set dirs>] NAME=ckpt[@large] NAME=teacher:ckpt
Several label sets (rounds of phone dumps) can be joined with commas; each needs img/ and labels.
Besides the app thresholds it prints annoying covers at EQUAL recall (90/95/100% of L2), the fair way to
compare models whose scores are calibrated differently.
SAVE=<file.npz> also writes every model's L2 score per region (+ y2 and the annoying mask) for
ml/phone_bootstrap.py (paired 95% intervals).
"""
import glob, json, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levels import l2_kind, targets  # noqa: E402
from phone_eval import student, teacher  # noqa: E402

H, IMG = {}, {}
for D in sys.argv[1].split(","):
    # Guide v4 labels (2 Haiku votes + Opus on disagreements, ml/phone_label_merge.py) when present.
    for p in ([f"{D}/labels_v4.jsonl"] if os.path.exists(f"{D}/labels_v4.jsonl")
              else sorted(glob.glob(f"{D}/labels_haiku_batch*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l); H[r["id"]] = r; IMG[r["id"]] = f"{D}/img/{r['id']}.jpg"
rows = []
for i, a in H.items():
    t = targets(a)
    if t is None and a.get("unreadable") and a.get("woman_visible", "none") == "none" and not a.get("man_visible"):
        t = dict(t_woman=0, t_casual=0, t_reveal=0, t_manpart=0, t_nude=0, t_strong=0)  # UI/text only
    if t is not None:
        rows.append((i, t))
kind = np.array([l2_kind(H[i]) or "" for i, _ in rows])
cut = np.array([bool(H[i].get("cut_off")) for i, _ in rows])
# TH=<sidecar.json> evaluates other thresholds than the app's (e.g. calibrate.py --out for a candidate model).
th = json.load(open(os.environ.get("TH", "apps/android-spike/app/src/main/assets/modesty_320.json")))["thresholds"]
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
print(f"{len(rows)} regions | L2 pos {int(y['t_reveal'].sum())} (strong {(kind == 'strong').sum()}, shoulders only "
      f"{(kind == 'shoulders').sum()}, cut off {(cut & y['t_reveal'].astype(bool)).sum()}) | L3 pos {int(y['t_casual'].sum())} women {int(y['t_woman'].sum())} nude {int(y['t_nude'].sum())}")
SAVED = {}
for name, f in models.items():
    # PHONE_SCALE=2: the label_set crops come from screen.jpg at half the phone's pixels; upscale them back to the
    # region's real size on the Redmi (matters only for LETTERBOX=pad, where small regions are not stretched).
    sc = float(os.environ.get("PHONE_SCALE", "1"))
    op = lambda i: (lambda im: im.resize((round(im.width * sc), round(im.height * sc)), Image.BILINEAR) if sc != 1 else im)(  # noqa: E731
        Image.open(IMG[i]).convert("RGB"))
    S = np.array([f(op(i)) for i, _ in rows])
    s2 = np.maximum(S[:, 2], S[:, 4])
    y2 = y["t_reveal"].astype(bool)
    cov2 = (s2 >= th["t_reveal"]) | (S[:, 1] >= th["t_casual_at_l2"]) | (S[:, 4] >= th["t_nude"])
    if "t_strong" in th and S.shape[1] > 5:  # the app's level-2 rule with a usable strong output
        cov2 |= S[:, 5] >= th["t_strong"]
    cov4 = cov2 | (S[:, 1] >= th["t_casual"]) | (S[:, 0] >= th["t_woman"])
    y4 = y["t_woman"].astype(bool)
    cov3 = cov2 | (S[:, 1] >= th["t_casual"])
    y3 = y["t_casual"].astype(bool)
    ann = (~y2) & ((y["t_woman"] == 0) | (y["t_casual"] == 0))  # no woman or a modest woman
    print(f"{name:4s} L2 AUC {auc(s2, y2):.3f} | app thr: L2 recall {cov2[y2].mean():.0%} annoying covers {cov2[ann].mean():.0%} "
          f"| L3 recall {cov3[y3].mean():.0%} covers on no-woman {cov3[y['t_woman'] == 0].mean():.0%} | nude>thr on non-nude {(S[:, 4] >= th['t_nude'])[y['t_nude'] == 0].mean():.0%}")
    rec = lambda m: f"{cov2[m].mean():.0%} ({cov2[m].sum()}/{m.sum()})" if m.any() else "-"  # noqa: E731
    print(f"     L2 recall by kind: strong {rec(kind == 'strong')} | shoulders only {rec(kind == 'shoulders')} "
          f"| cut off {rec(cut & y2)} | whole {rec(~cut & y2)}")
    eq = []
    for rec_t in (.90, .95, 1.0):
        thr = np.sort(s2[y2])[int(np.floor((1 - rec_t) * y2.sum() + 1e-9))]
        eq.append(f"{rec_t:.0%}: {(s2[ann] >= thr).mean():.0%}")
    print("     annoying covers at equal L2 recall: " + " | ".join(eq))
    SAVED[name] = s2
    print(f"     L4 (every woman): recall {cov4[y4].mean():.1%} ({cov4[y4].sum()}/{y4.sum()}) | covers on no-woman "
          f"{cov4[~y4].mean():.0%} | L2 covers on L4-only women {cov2[y4 & (y['t_casual'] == 0)].mean():.0%}")
if os.environ.get("SAVE"):
    y2 = y["t_reveal"].astype(bool)
    ann = (~y2) & ((y["t_woman"] == 0) | (y["t_casual"] == 0))
    np.savez(os.environ["SAVE"], ids=np.array([i for i, _ in rows]), y2=y2, ann=ann, **{"s_" + k: v for k, v in SAVED.items()})
    print("saved", os.environ["SAVE"])
