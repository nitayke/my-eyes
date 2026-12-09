"""Compare two students on the labeled phone regions, split by how the L2 positive looks: cut off by the region edge
vs whole, strong vs shoulders only. Answers "are the extra misses of model B only edge cases?".

    ml/.venv/Scripts/python ml/phone_cut_compare.py apps/android-spike/tools/build/label_set,apps/android-spike/tools/build/label_set_r3 \
        A=ml/out/student_v7/out/best.pt@large B=ml/out/student_v8/out/best.pt

Score = max(t_reveal, t_nude) (the L2 score of phone_label_eval.py). Every comparison is at EQUAL recall, so the
models' different calibration does not matter. Scores are cached in ml/out/phone_cut_<name>.npy.
"""
import glob, json, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levels import l2_kind, targets  # noqa: E402

H, IMG = {}, {}
for D in sys.argv[1].split(","):
    for p in ([f"{D}/labels_v4.jsonl"] if os.path.exists(f"{D}/labels_v4.jsonl")
              else sorted(glob.glob(f"{D}/labels_haiku_batch*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l); H[r["id"]] = r; IMG[r["id"]] = f"{D}/img/{r['id']}.jpg"
rows = []
for i, a in H.items():
    t = targets(a)
    if t is None and a.get("unreadable") and a.get("woman_visible", "none") == "none" and not a.get("man_visible"):
        t = dict(t_woman=0, t_casual=0, t_reveal=0, t_manpart=0, t_nude=0, t_strong=0)
    if t is not None:
        rows.append((i, t))
ids = [i for i, _ in rows]
kind = np.array([l2_kind(H[i]) or "" for i in ids])
cut = np.array([bool(H[i].get("cut_off")) for i in ids])
y2 = np.array([r[1]["t_reveal"] for r in rows]).astype(bool)
ann = (~y2) & ((np.array([r[1]["t_woman"] for r in rows]) == 0) | (np.array([r[1]["t_casual"] for r in rows]) == 0))

S = {}
for e in sys.argv[2:]:
    name, ck = e.split("=", 1)
    cache = f"ml/out/phone_cut_{name}_{os.path.basename(os.path.dirname(os.path.dirname(ck.split('@')[0])))}.npy"
    if os.path.exists(cache):
        sc = np.load(cache)
    else:
        from phone_eval import student
        f = student(ck)
        sc = np.array([f(Image.open(IMG[i]).convert("RGB")) for i in ids])
        np.save(cache, sc)
    S[name] = np.maximum(sc[:, 2], sc[:, 4])


def auc(s, yy):
    if yy.all() or (~yy).all():
        return float("nan")
    r = np.empty(len(s)); r[np.argsort(s)] = np.arange(1, len(s) + 1)
    return (r[yy].sum() - yy.sum() * (yy.sum() + 1) / 2) / (yy.sum() * (~yy).sum())


def thr_at(s, pos, rec):
    return np.sort(s[pos])[int(np.floor((1 - rec) * pos.sum() + 1e-9))]


groups = {"all L2": y2, "whole (not cut)": y2 & ~cut, "cut off": y2 & cut,
          "strong": y2 & (kind == "strong"), "strong, whole": y2 & (kind == "strong") & ~cut,
          "shoulders only": y2 & (kind == "shoulders")}
print(f"{len(rows)} regions | annoying pool {ann.sum()} | " + " | ".join(f"{g} {m.sum()}" for g, m in groups.items()))
names = list(S)
print("\nL2 AUC (positives of the group vs the annoying pool), paired bootstrap B-A 95% CI")
rng = np.random.default_rng(0)
for g, pos in groups.items():
    sel = pos | ann
    yy = pos[sel]
    a = {n: auc(S[n][sel], yy) for n in names}
    line = f"  {g:16s} " + "  ".join(f"{n} {a[n]:.3f}" for n in names)
    if len(names) == 2:
        P, N = np.where(yy)[0], np.where(~yy)[0]
        d = []
        for _ in range(2000):
            k = np.concatenate([rng.choice(P, len(P)), rng.choice(N, len(N))])
            d.append(auc(S[names[1]][sel][k], yy[k]) - auc(S[names[0]][sel][k], yy[k]))
        lo, hi = np.percentile(d, [2.5, 97.5])
        line += f"  | diff {a[names[1]] - a[names[0]]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    print(line)

print("\nAnnoying covers when the threshold is set for recall R on the group (other positives may be missed)")
for g in ("all L2", "whole (not cut)", "strong", "strong, whole"):
    pos = groups[g]
    print(f"  recall target on {g}:")
    for rec in (.90, .95, 1.0):
        print(f"    {rec:.0%}: " + "  ".join(f"{n} {(S[n][ann] >= thr_at(S[n], pos, rec)).mean():.0%}" for n in names))

print("\nAt 95% recall on all L2: who is missed")
for n in names:
    t = thr_at(S[n], y2, .95)
    miss = y2 & (S[n] < t)
    print(f"  {n}: {miss.sum()} missed: cut {int((miss & cut).sum())}, whole {int((miss & ~cut).sum())}; "
          f"strong {int((miss & (kind == 'strong')).sum())}, shoulders {int((miss & (kind == 'shoulders')).sum())}")
if len(names) == 2:
    A, B = names
    tA, tB = thr_at(S[A], y2, .95), thr_at(S[B], y2, .95)
    onlyB = y2 & (S[B] < tB) & (S[A] >= tA)
    onlyA = y2 & (S[A] < tA) & (S[B] >= tB)
    for lab, m in ((f"missed by {B} only", onlyB), (f"missed by {A} only", onlyA)):
        print(f"  {lab}:")
        for k in np.where(m)[0]:
            print(f"    {ids[k]}  {kind[k] or '-':9s} cut={cut[k]!s:5s} {A}={S[A][k]:.2f} {B}={S[B][k]:.2f}")
