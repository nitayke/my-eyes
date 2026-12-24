"""Thresholds for the paid-launch targets of spec 2.3.4, from cached locked-test scores (seconds, no GPU).

    ml/.venv/Scripts/python ml/calibrate_paid.py [--strings2] f19 [f24 ...]        a "+" in a name = average of teachers (never on the phone)
`--strings2`: the definition proposed on 24 Dec 2026 (not decided): a thong-type garment (`nude_kind` = string) is level 2, not level 1.

Targets: level-1 recall >= 99.5% with <= 25% covers of what is not nude (swimwear and shirtless men included); level-2 strong recall >= 97% on
phone regions with <= 20% annoying covers (no person, modest woman, man) on phone regions, and nudity is never missed at level 2 either (>= 99.5%).
Rule (WG = "a woman is there" = woman >= 0.3):
  level 1 covers when nude >= tn1 with a woman there, or nude >= tm1 without one;
  level 2 covers when nude >= tn2 / tm2 (they may be higher than at level 1: `strong` catches nudity too), or strong >= ts with woman >= 0.4.
The thresholds are the ones with the fewest needless covers among those that keep the target recalls on the calibration rows. Four versions of the rule
are compared: one nudity threshold for everything (the app until 24 Dec 2026), its own for pictures without a woman, its own for level 2, and both.
Two honest readings: 5 folds over all rows, whole searches together (picked on four, reported on the fifth), and picked on DEV, reported on TEST (DEV has
too few positives for 97% and 99.5%, so read the folds first). The thresholds to ship are picked on all rows."""
import json
import os
import sys

import numpy as np

from locked_test import MANIFEST

W, C, R, M, N, G = range(6)
ANNOY = ("no_person", "modest_woman", "man")
T1, T2, WG, GW = 0.995, 0.97, 0.3, 0.4
GRID = np.array([1e-6, .0005, .001, .002, .003, .004, .006, .008, .012, .016, .024, .035, .05, .07, .1, .15, .2, .3, .4, .5, .6])
RULES = (("one nudity threshold", False, False), ("its own without a woman", True, False), ("its own at level 2", False, True), ("both", True, True))


def load(n):
    if "+" in n:
        ts = [load(x) for x in n.split("+")]
        lg = lambda v: np.log(np.clip(v, 5e-4, 1 - 5e-4) / (1 - np.clip(v, 5e-4, 1 - 5e-4)))  # noqa: E731
        return {k: 1 / (1 + np.exp(-np.mean([lg(np.array(t[k], float)) for t in ts], 0))) for k in ts[0] if all(k in t for t in ts)}
    for v in ("v7", "v6", "v5", "v4"):
        p = f"ml/out/locked_{v}_scores_{n}.json"
        if os.path.exists(p):
            return json.load(open(p))
    raise SystemExit(f"no cached scores for {n}")


def nude_rule(x, tn, tm):
    return np.where(x[:, W] >= WG, x[:, N] >= tn, x[:, N] >= tm)


def level2(x, tn2, tm2, ts):
    return nude_rule(x, tn2, tm2) | ((x[:, W] >= GW) & (x[:, G] >= ts))


def fit(x, g, m, men, two):
    """(tn1, tm1, tn2, tm2, ts) on the rows `m`: the fewest needless covers that keep the target recalls."""
    nude, notnude, strong, annoy = (g[k] & m for k in ("nude", "notnude", "strong", "annoy"))
    best = (2.0, GRID[0], GRID[0])
    for tn in GRID:
        for tm in (GRID[GRID >= tn] if men else [tn]):
            c = nude_rule(x, tn, tm)
            if c[nude].mean() >= T1 - 1e-9:
                best = min(best, (c[notnude].mean(), tn, tm))
    _, tn, tm = best
    s = np.where(x[:, W] >= GW, x[:, G], 0)

    def highest(pos, rec, by_nude):
        """The highest `strong` threshold that brings the recall of `pos` to `rec`, given what the nudity rule already covers."""
        k = int(np.ceil(rec * pos.sum() - 1e-9)) - int((pos & by_nude).sum())
        left = np.sort(s[pos & ~by_nude])[::-1]
        return 1.0 if k <= 0 else max(float(left[k - 1]), 1e-6)

    best = (2.0, tn, tm, 1e-6)
    for tn2 in (GRID[GRID >= tn] if two else [tn]):
        for tm2 in ((GRID[GRID >= max(tm, tn2)] if men else [tn2]) if two else [tm]):
            by_nude = nude_rule(x, tn2, tm2)
            ts = min(highest(strong, T2, by_nude), highest(nude, T1, by_nude))
            best = min(best, (level2(x, tn2, tm2, ts)[annoy].mean(), tn2, tm2, ts))
    return (tn, tm) + best[1:]


def main():
    args = sys.argv[1:]
    rows = [json.loads(line) for line in open(MANIFEST, encoding="utf-8")]
    if "--strings2" in args:
        args.remove("--strings2")
        for r in rows:
            if r.get("nude_kind") == "string":
                r["cat"], r["labels"] = "l2_strong", dict(r["labels"], t_nude=0, t_strong=1)
    cat = np.array([r["cat"] for r in rows])
    dev = np.array([r["part"] == "dev" for r in rows])
    lab = lambda t: np.array([-1 if r["labels"].get(t) is None else r["labels"][t] for r in rows])  # noqa: E731
    phone = np.isin([r["set"] for r in rows], ("phone4", "phone"))
    g = dict(nude=lab("t_nude") == 1, notnude=(lab("t_nude") == 0) & ((lab("t_strong") >= 0) | (cat == "nude_neg")),
             strong=phone & (cat == "l2_strong"), annoy=phone & np.isin(cat, ANNOY))
    print({k: (int(v.sum()), f"dev {int((v & dev).sum())}") for k, v in g.items()})
    key = np.array([r.get("query") or os.path.basename(r["path"]).rsplit("_", 1)[0] for r in rows])
    names, fold = np.unique(key, return_inverse=True)
    fold = np.random.default_rng(0).permutation(len(names))[fold] % 5
    for n in args:
        s = load(n)
        ok = np.array([r["sha1"] in s for r in rows])
        x = np.array([s[r["sha1"]] if o else [0] * 6 for r, o in zip(rows, ok)], float)[:, :6]
        if not ok.all():
            print(f"{n}: {int((~ok).sum())} rows have no score, left out")

        def text(one, two, m):
            f = lambda c, v: 100 * c[v & m].mean()  # noqa: E731
            return (f"{f(one, g['nude']):5.1f} / {f(one, g['notnude']):4.1f} | {f(two, g['strong']):5.1f} ({f(two, g['nude']):5.1f}) / {f(two, g['annoy']):4.1f} "
                    f"({', '.join(f'{f(two, phone & (cat == a)):.1f}' for a in ANNOY)})")

        print(f"\n{n}: L1 recall / covers of what is not nude | L2 strong recall (nudity) / annoying covers (no person, modest, man)")
        for tag, men, two in RULES:
            one, sec = np.zeros(len(rows), bool), np.zeros(len(rows), bool)
            for k in range(5):
                t = fit(x, g, ok & (fold != k), men, two)
                h = fold == k
                one[h], sec[h] = nude_rule(x, *t[:2])[h], level2(x, *t[2:])[h]
            d = fit(x, g, ok & dev, men, two)
            print(f"  {tag:24s} folds     {text(one, sec, ok)}")
            print(f"  {'':24s} dev->test {text(nude_rule(x, *d[:2]), level2(x, *d[2:]), ok & ~dev)}")
            print(f"  {'':24s} ship: level 1 nude {'%.4g / %.4g' % fit(x, g, ok, men, two)[:2]}, level 2 nude {'%.4g / %.4g, strong %.3f' % fit(x, g, ok, men, two)[2:]}")


if __name__ == "__main__":
    main()
