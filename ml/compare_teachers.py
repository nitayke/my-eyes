"""Teacher against teacher on the locked phone regions, from cached scores (seconds, no GPU).

    ml/.venv/Scripts/python ml/compare_teachers.py ft10 [ft8]        ft10+ft8 = the average of the two (mean of logits)

Go rule (24 Dec 2026, written before the first ft10 score was seen). DEV = phone + phone4 dev decides, TEST = phone4 test reports:
  1. DEV: annoying covers (no person, modest woman, man) averaged over 90 / 95 / 97 / 98% L2-strong recall are lower than the reference's;
  2. DEV: nude false covers at 99% recall are not more than 2 points higher;
  3. TEST is not significantly worse in either. Thresholds are set on the same rows, for both models alike. Intervals: paired bootstrap.
The caches come from ml/score_teacher.py."""
import json, os, sys, numpy as np
from locked_test import MANIFEST
new, ref = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "ft8")
def load(n):
    if "+" in n:  # mean of the logits of several teachers (labels only, never on the device); needs rows scored by all
        T = [load(x) for x in n.split("+")]; lg = lambda v: np.log(np.clip(v, 5e-4, 1 - 5e-4) / (1 - np.clip(v, 5e-4, 1 - 5e-4)))
        return {k: (1 / (1 + np.exp(-np.mean([lg(np.array(t[k], float)) for t in T], 0)))).tolist() for k in T[0] if all(k in t for t in T)}
    for v in ("v7", "v6", "v5", "v4"):
        p = f"ml/out/locked_{v}_scores_{n}.json"
        if os.path.exists(p): return json.load(open(p))
S = {n: load(n) for n in (ref, new)}
rows = [json.loads(l) for l in open(MANIFEST, encoding="utf-8")]; n0 = len(rows)
rows = [r for r in rows if all(r["sha1"] in S[n] for n in S)]; print(f"rows scored by both: {len(rows)} of {n0}")
X = {n: np.array([S[n][r["sha1"]] for r in rows], float) for n in S}
cat = np.array([r["cat"] for r in rows]); st = np.array([r["set"] for r in rows]); dev = np.array([r["part"] == "dev" for r in rows])
L = lambda t: np.array([-1 if r["labels"].get(t) is None else r["labels"][t] for r in rows])
rng = np.random.default_rng(0); W, C, R, M, N, G = range(6)
def fpr(s, p, q, r):
    v = np.sort(s[p]); return (s[q] >= max(v[int(np.floor((1 - r) * len(v) + 1e-9))], 1e-6)).mean()
def auc(s, p, q):
    v = np.concatenate([s[p], s[q]]); o = np.argsort(np.argsort(v, kind="stable")) + 1.0
    u, inv = np.unique(v, return_inverse=True); m = np.bincount(inv, o) / np.bincount(inv); return (m[inv][:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(q))
def table(title, score, P, Q, recs, B=1000):
    if len(P) < 15 or len(Q) < 15: print(f"{title}: too few ({len(P)} / {len(Q)})"); return
    s = {n: score(X[n]) for n in S}
    def f(n, p, q): v = [fpr(s[n], p, q, r) for r in recs]; return np.array(v + [np.mean(v)])
    a, b = f(ref, P, Q), f(new, P, Q); d = []
    for _ in range(B):
        p, q = rng.choice(P, len(P)), rng.choice(Q, len(Q)); d.append(f(new, p, q) - f(ref, p, q))
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    print(f"{title}  (yes {len(P)}, no {len(Q)})  AUC {ref} {auc(s[ref], P, Q):.4f} -> {new} {auc(s[new], P, Q):.4f}")
    for k, r in enumerate(list(recs) + ["mean"]):
        print(f"    {('recall %.1f%%' % (100 * r)) if r != 'mean' else 'mean':13s} {ref} {100 * a[k]:5.1f}%   {new} {100 * b[k]:5.1f}%   diff {100 * (b[k] - a[k]):+5.1f} [{100 * lo[k]:+.1f}, {100 * hi[k]:+.1f}]{'*' if lo[k] > 0 or hi[k] < 0 else ''}")
ph = np.isin(st, ("phone", "phone4")); ann = np.isin(cat, ("no_person", "modest_woman", "man")); parts = (("DEV phone+phone4", ph & dev), ("TEST phone4", (st == "phone4") & ~dev))
print("\n== 1. level 2: strong head, annoying covers at equal L2-strong recall")
for t, m in parts: table(t, lambda x: x[:, G], np.where(m & (cat == "l2_strong"))[0], np.where(m & ann)[0], (.90, .95, .97, .98))
print("\n== 1b. TEST per group, same thresholds")
for g in ("no_person", "modest_woman", "man"): table("  " + g, lambda x: x[:, G], np.where(parts[1][1] & (cat == "l2_strong"))[0], np.where(parts[1][1] & (cat == g))[0], (.95, .97), 400)
print("\n== 2. level 1: nude head, everything that is neither nude nor strong")
for t, m in (("DEV all sets", dev), ("TEST all sets", ~dev)): table(t, lambda x: x[:, N], np.where(m & (L("t_nude") == 1))[0], np.where(m & (L("t_nude") == 0) & (L("t_strong") == 0))[0], (.98, .99, .995))
print("\n== 3. level 3 (new definitions): max(casual, reveal, strong), phone regions with a woman")
l3 = np.maximum(L("t_casual"), L("t_reveal"))
for t, m in parts: table(t, lambda x: np.maximum(np.maximum(x[:, C], x[:, R]), x[:, G]), np.where(m & (l3 == 1) & (L("t_woman") == 1))[0], np.where(m & (l3 == 0) & (L("t_strong") == 0) & (L("t_woman") == 1))[0], (.90, .95, .97))
