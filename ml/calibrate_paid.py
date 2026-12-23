"""Thresholds for the paid-launch targets of spec 2.3.4, from cached locked-test scores (seconds, no GPU).

    ml/.venv/Scripts/python ml/calibrate_paid.py f19 [f24 ...]        a "+" in a name = average of teachers (never on the phone)

Rule of the app: level 1 covers when `nude >= tn` and `max(woman, manPartial) >= gn`; level 2 also when `strong >= ts` and `woman >= gw`.
Targets: level-1 recall >= 99.5% with <= 25% covers of what is not nude (swimwear and shirtless men included); level-2 strong recall >= 97% on
phone regions with <= 20% annoying covers (no person, modest woman, man) on phone regions.
For every pair of gates (gn, gw) the two thresholds are the highest that reach the target recalls on the calibration rows.
Two honest readings: (a) picked on DEV, reported on TEST; (b) 5 folds over all rows, whole searches together: picked on four folds, reported on
the fifth. (b) is the better estimate, because DEV alone has too few positives for 97% and 99.5%. The thresholds to ship are picked on all rows."""
import json
import os
import sys

import numpy as np

W, C, R, M, N, G = range(6)
ANNOY = ("no_person", "modest_woman", "man")
T1, T2 = 0.995, 0.97
GATES = [(gn, gw) for gn in (0.0, 0.1, 0.3, 0.5) for gw in (0.0, 0.05, 0.1, 0.2, 0.4)]


def load(n):
    if "+" in n:
        ts = [load(x) for x in n.split("+")]
        lg = lambda v: np.log(np.clip(v, 5e-4, 1 - 5e-4) / (1 - np.clip(v, 5e-4, 1 - 5e-4)))  # noqa: E731
        return {k: 1 / (1 + np.exp(-np.mean([lg(np.array(t[k], float)) for t in ts], 0))) for k in ts[0] if all(k in t for t in ts)}
    for v in ("v6", "v5", "v4"):
        p = f"ml/out/locked_{v}_scores_{n}.json"
        if os.path.exists(p):
            return json.load(open(p))
    raise SystemExit(f"no cached scores for {n}")


def thr(s, rec):
    """The highest threshold that keeps `rec` of the scores `s`."""
    q = np.sort(s)
    return max(float(q[int(np.floor((1 - rec) * len(q) + 1e-9))]), 1e-6) if len(q) else 1.0


def pick(x, nude, strong, gn, gw):
    tn = thr(np.where(np.maximum(x[:, W], x[:, M]) >= gn, x[:, N], 0)[nude], T1)
    by_nude = (x[:, N] >= tn) & (np.maximum(x[:, W], x[:, M]) >= gn)
    left = strong & ~by_nude                       # exposed regions the nude rule does not already cover
    need = max(0, int(np.ceil(T2 * strong.sum() - 1e-9)) - int((strong & by_nude).sum()))
    s = np.sort(np.where(x[:, W] >= gw, x[:, G], 0)[left])[::-1]
    return tn, max(float(s[need - 1]), 1e-6) if 0 < need <= len(s) else 1.0


def cover(x, tn, ts, gn, gw):
    one = (x[:, N] >= tn) & (np.maximum(x[:, W], x[:, M]) >= gn)
    return one, one | ((x[:, G] >= ts) & (x[:, W] >= gw))


def main():
    rows = [json.loads(line) for line in open("ml/locked_test_v6.jsonl", encoding="utf-8")]
    cat = np.array([r["cat"] for r in rows])
    st = np.array([r["set"] for r in rows])
    dev = np.array([r["part"] == "dev" for r in rows])
    lab = lambda t: np.array([-1 if r["labels"].get(t) is None else r["labels"][t] for r in rows])  # noqa: E731
    phone = np.isin(st, ("phone4", "phone"))
    g = dict(nude=lab("t_nude") == 1, notnude=(lab("t_nude") == 0) & ((lab("t_strong") >= 0) | (cat == "nude_neg")),
             strong=phone & (cat == "l2_strong"), annoy=phone & np.isin(cat, ANNOY))
    print({k: (int(v.sum()), f"dev {int((v & dev).sum())}") for k, v in g.items()})
    key = np.array([r.get("query") or os.path.basename(r["path"]).rsplit("_", 1)[0] for r in rows])
    names, fold = np.unique(key, return_inverse=True)
    fold = np.random.default_rng(0).permutation(len(names))[fold] % 5

    def rates(one, two, m):
        f = lambda c, k: 100 * c[g[k] & m].mean()  # noqa: E731
        return [f(one, "nude"), f(one, "notnude"), f(two, "strong"), f(two, "annoy")] + [100 * two[phone & (cat == a) & m].mean() for a in ANNOY]

    head = "L1 recall / L1 false covers | L2 recall / annoying covers (no person, modest, man)"
    fmt = lambda v: f"{v[0]:5.1f} / {v[1]:5.1f} | {v[2]:5.1f} / {v[3]:5.1f} ({v[4]:.1f}, {v[5]:.1f}, {v[6]:.1f})"  # noqa: E731
    for n in sys.argv[1:]:
        s = load(n)
        ok = np.array([r["sha1"] in s for r in rows])
        x = np.array([s[r["sha1"]] if o else [0] * 6 for r, o in zip(rows, ok)], float)[:, :6]
        if not ok.all():
            print(f"{n}: {int((~ok).sum())} rows have no score, left out")
        best = {}
        for gn, gw in GATES:
            def run(cal):
                return pick(x[cal], g["nude"][cal], g["strong"][cal], gn, gw)
            one, two = np.zeros(len(rows), bool), np.zeros(len(rows), bool)
            for k in range(5):
                tn, ts = run(ok & (fold != k))
                a, b = cover(x, tn, ts, gn, gw)
                one[fold == k], two[fold == k] = a[fold == k], b[fold == k]
            td = run(ok & dev)
            cost = 100 * (one[g["notnude"] & ok].mean() + two[g["annoy"] & ok].mean())
            best[(gn, gw)] = (cost, rates(one, two, ok), rates(*cover(x, *td, gn, gw), ok & ~dev), run(ok))
        print(f"\n{n}: {head}")
        for (gn, gw), (c, cv, te, t) in sorted(best.items(), key=lambda kv: kv[1][0])[:3] + [((0.5, 0.4), best[(0.5, 0.4)])]:
            print(f"  gates {gn:.2f} / {gw:.2f}  ship: nude {t[0]:.4f} strong {t[1]:.3f}\n    5 folds   {fmt(cv)}\n    dev->test {fmt(te)}")


if __name__ == "__main__":
    main()
