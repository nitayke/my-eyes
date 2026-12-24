"""Student vs reference vs teacher on the locked set, from cached scores (`locked_test.py eval` writes them). ~20 s.

    ml/.venv/Scripts/python ml/compare_students.py f21 [--ref f19] [--also f20,f17]

1. Phone regions (phone4 test), strong head alone: annoying covers (no person / modest woman / man) at equal L2-strong recall.
2. The app rule. The candidate's two thresholds are picked on DEV: the fewest false covers whose L1 and L2 recall are not
   below the reference's at its shipped thresholds. TEST only reports. Paired bootstrap (rows) for every difference.
3. The same rule per content group, and world views when cached.
"""
import argparse
import json
import os

import numpy as np

from locked_test import MANIFEST

WOMAN, MANP, NUDE, STRONG = 0, 3, 4, 5
SHIPPED = dict(f19=(0.049, 0.323), f24=(0.048, 0.320), f24p=(0.088, 0.240), f29f=(0.05, 0.265), f30b=(0.07, 0.323))
ANNOY = ("no_person", "modest_woman", "man")


def scores(name):
    for v in ("v7", "v6", "v5", "v4", "v3", "v2", "v1"):
        p = f"ml/out/locked_{v}_scores_{name}.json"
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
    raise SystemExit(f"no cached scores for {name}: run ml/locked_test.py eval first")


def rule(s, tn, ts):
    person = np.maximum(s[:, WOMAN], s[:, MANP]) >= 0.5
    return ((s[:, NUDE] >= tn) & person) | ((s[:, WOMAN] >= 0.40) & (s[:, STRONG] >= ts))


def ci(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]" + ("*" if lo > 0 or hi < 0 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ref", default="f19")
    ap.add_argument("--also", default="")
    a = ap.parse_args()
    names = [a.ref, a.model] + [x for x in a.also.split(",") if x] + ["ft8"]
    S = {n: scores(n) for n in names}
    rows = [json.loads(line) for line in open(MANIFEST, encoding="utf-8")]
    n_all = len(rows)
    rows = [r for r in rows if all(r["sha1"] in S[n] for n in names)]
    print(f"rows scored by all: {len(rows)} of {n_all}")
    X = {n: np.array([S[n][r["sha1"]] for r in rows], float) for n in names}
    cat = np.array([r["cat"] for r in rows])
    dev = np.array([r["part"] == "dev" for r in rows])
    st = np.array([r["set"] for r in rows])
    lab = lambda t: np.array([r["labels"].get(t) == 1 for r in rows])  # noqa: E731
    l1, l2 = lab("t_nude"), lab("t_strong")
    neg = ~l1 & ~l2 & np.array([r["labels"].get("t_strong") is not None for r in rows])
    rng = np.random.default_rng(0)

    print("\n1. phone4 test, strong head, annoying covers at equal L2-strong recall (threshold on the same rows)")
    P = np.where((st == "phone4") & ~dev & (cat == "l2_strong"))[0]
    N = np.where((st == "phone4") & ~dev & np.isin(cat, ANNOY))[0]
    strong = {n: X[n][:, STRONG] for n in names}
    recs = (0.90, 0.95, 0.97, 0.98)

    def fc(n, p, q):
        s = np.sort(strong[n][p])
        return np.array([(strong[n][q] >= max(s[int(np.floor((1 - r) * len(s) + 1e-9))], 1e-6)).mean() for r in recs])
    boot = [(rng.choice(P, len(P)), rng.choice(N, len(N))) for _ in range(1000)]
    ref_b = np.array([fc(a.ref, p, q) for p, q in boot])
    for n in names:
        v = fc(n, P, N)
        d = "" if n == a.ref else "  diff " + " ".join(ci(x) for x in (np.array([fc(n, p, q) for p, q in boot]) - ref_b).T)
        print(f"  {n:6s} " + " / ".join(f"{100 * x:.1f}" for x in v) + f"  (recall {recs}){d}")

    print("\n2. app rule, thresholds picked on dev to keep the reference's L1 and L2 recall")
    tn0, ts0 = SHIPPED[a.ref]
    base = rule(X[a.ref], tn0, ts0)
    goal1, goal2 = base[dev & l1].mean(), base[dev & l2].mean()
    T, C = {a.ref: (tn0, ts0)}, {a.ref: base}
    for n in names[1:]:
        best = None
        for tn in np.unique(np.round(np.geomspace(0.003, 0.6, 70), 4)):
            for ts in np.arange(0.05, 0.80, 0.01):
                c = rule(X[n][dev], tn, ts)
                if c[l1[dev]].mean() >= goal1 - 1e-9 and c[l2[dev]].mean() >= goal2 - 1e-9:
                    f = c[neg[dev]].mean()
                    if best is None or f < best[0]:
                        best = (f, tn, round(float(ts), 3))
        if best is None:
            print(f"  {n}: cannot reach the reference's dev recall")
            continue
        T[n] = best[1:]
        C[n] = rule(X[n], *T[n])
    for part, m in (("dev", dev), ("test", ~dev)):
        for n in C:
            out = []
            for tag, g in (("L1 recall", l1), ("L2 recall", l2), ("false covers", neg)):
                ix = np.where(m & g)[0]
                d = C[n][ix].astype(float) - C[a.ref][ix]
                b = "" if n == a.ref else " " + ci(d[rng.integers(0, len(ix), (2000, len(ix)))].mean(1))
                out.append(f"{tag} {100 * C[n][ix].mean():.1f}%{b}")
            print(f"  {part:4s} {n:6s} nude {T[n][0]:.3f} strong {T[n][1]:.3f}  " + " | ".join(out))

    print("\n3. same rule, covered share per group (dev + test)")
    ph = np.isin(st, ("phone4", "phone"))
    for tag, g in [(f"{w} {c}", (ph if w == "phone" else ~ph) & (cat == c) & neg) for w in ("phone", "other") for c in ANNOY] \
            + [("nude_neg", cat == "nude_neg"), ("phone L2 strong recall", ph & (cat == "l2_strong"))]:
        if g.sum() >= 15:
            print(f"  {tag:24s} n={g.sum():4d}  " + "  ".join(f"{n} {100 * C[n][g].mean():.1f}%" for n in C))
    if os.path.exists("ml/out/world_views/views.json"):
        V = [v["path"] for v in json.load(open("ml/out/world_views/views.json", encoding="utf-8")) if v["bucket"] == "world"]
        for n in C:
            p = f"ml/out/world_views/scores_{n}.json"
            if os.path.exists(p):
                W = json.load(open(p, encoding="utf-8"))
                print(f"  world views {n}: {100 * rule(np.array([W[v] for v in V], float), *T[n]).mean():.1f}% of {len(V)}")


if __name__ == "__main__":
    main()
