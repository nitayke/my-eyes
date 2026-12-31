"""The app's thresholds for a phone model, from its cached scores on the locked test (seconds, no GPU). Writes the sidecar that ModestyThresholds.kt reads.

    ml/.venv/Scripts/python ml/calibrate_app.py f30c --look --folds --compare f30b [--ckpt PATH] [--write apps/android-spike/app/src/main/assets/modesty_320.json]

--look: with the second view for close decisions (ml/second_look.py): what the app decides on depends on the thresholds and the other way round, so they are fitted in turns.
--folds: thresholds from four fifths of the test, numbers from the last fifth: the honest estimate.

The rule (FilterService.why; WG = "a woman is there" = woman >= 0.3):
  level 1    nude >= t_nude with a woman there, >= t_nude_no_woman without one;
  level 2    the same with t_nude_l2 / t_nude_no_woman_l2 (mostly higher: at level 2 `strong` catches nudity too), or woman >= 0.4 and strong >= t_strong
             (regions whose long side is <= 302 px on the Redmi, 110 dp: strong >= t_strong_small);
  level 3    level 2, or woman >= 0.3 and (reveal >= t_reveal or casual >= t_casual).
Three settings, each defined by the recalls it must keep on the locked test; the thresholds are the ones with the fewest needless covers among those:
  strict     the paid-launch targets of spec 2.3.4 (nudity 99.5%, level-2 content on phone regions 97%);
  balanced   the default: what the app catches today (f30b in 0.5.0-beta8 on the locked test v8), so a new version never catches less and everything gained goes to fewer needless covers;
  relaxed    fewer covers still.
--apps CKPT: covers on 135,677 regions of app screens (ml/app_eval.py) count too when the thresholds are chosen: drawings, icons and game art are rare in the locked test, so it hardly notices a nudity threshold that covers them
(25 Dec 2026: two last layers that are equal on the locked test covered 1,139 and 1,277 of these regions, only because of the thresholds). The recalls are kept on the locked test alone.
The app never lets strict be looser than balanced, nor relaxed stricter (ModestyThresholds.load), so the fitted thresholds are clamped the same way before they are measured."""
import argparse
import itertools
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibrate_paid import ANNOY, load  # noqa: E402
from dataset import group_key  # noqa: E402
from locked_test import MANIFEST  # noqa: E402
from second_look import INSET, MARGIN, cache, lg, moved, sg, views  # noqa: E402

W, C, R, M, N, G = range(6)
GRID = np.round(np.concatenate([[1e-6], sg(np.arange(-7.5, 1.0, 0.3))]), 4)  # nudity thresholds that are tried
WG, GW, SMALL_PX = 0.3, 0.4, 302
KEYS = ("t_nude", "t_nude_no_woman", "t_nude_l2", "t_nude_no_woman_l2", "t_strong", "t_strong_small", "t_reveal", "t_casual")
MODES = {  # recalls: nudity at level 1, nudity at level 2, level-2 content on phone regions, level-3 content on phone regions; the least `strong` of a small region
    "strict": dict(nude1=0.995, nude2=0.995, strong=0.97, l3=0.95, small=0.0),
    "balanced": dict(nude1=0.98, nude2=0.99, strong=0.919, l3=0.88, small=0.6),
    "relaxed": dict(nude1=0.96, nude2=0.98, strong=0.875, l3=0.83, small=0.6),
}


APPS = None  # --apps: (scores of the app regions that a threshold could cover, {level: what a cover of each one costs})
APP_COST = 4e-5  # of one needless cover there, on the scale of the share of needless covers on the locked phone regions: at level 2 both parts of the cost are about equal
APP_WEIGHT = {"drawn or a figure": (1, 1, 1), "no person": (1, 1, 1), "modest woman": (1, 1, 1), "man": (1, 1, 1), "level 3 content": (.3, .3, 0), "exposed": (.3, 0, 0), "not labeled": (.5, .5, .5), "unknown": (.3, .3, .3)}


def load_apps(ckpt):
    from app_eval import FEATS, labels, scores
    d, lab = np.load(FEATS), labels()
    x, kind = scores(d["h"], ckpt), [lab.get(str(i), "not labeled") for i in d["ids"]]
    hot = (x[:, N] > 3e-4) | ((x[:, W] >= WG) & ((x[:, G] > .005) | (x[:, R] > .02) | (x[:, C] > .02)))
    kind = np.array(kind)[hot]
    return x[hot], {k: np.array([APP_WEIGHT[v][k - 1] for v in kind]) for k in (1, 2, 3)}


def fold_group(r):
    """Canonical query / screen / web-page / photo-series key so crops of one source never split across CV folds."""
    if r.get("query"):
        return f"{r.get('set', '')}:{r['query']}"
    p = r["path"].replace("\\", "/")
    if "/label_set" in p:
        return "phone:" + re.sub(r"_\d+$", "", os.path.splitext(os.path.basename(p))[0])
    return group_key(p, r.get("src"))


def grouped_folds(rows, k=5, seed=5):
    """Assigns every row to one of `k` folds by `fold_group(r)`, keeping fold sizes balanced."""
    groups = [fold_group(r) for r in rows]
    counts = {}
    for g in groups:
        counts[g] = counts.get(g, 0) + 1
    order = list(np.random.default_rng(seed).permutation(sorted(counts)))
    totals = [0] * k
    assign = {}
    for g in order:
        f = int(np.argmin(totals))
        assign[g] = f
        totals[f] += counts[g]
    return np.array([assign[g] for g in groups])


def on_apps(level, t):
    """What the covers of these thresholds on the app screens cost (one view, no small regions)."""
    return 0.0 if APPS is None else APP_COST * float(APPS[1][level][cover(APPS[0], np.zeros(len(APPS[0]), bool), level, t)].sum())


def nude_rule(x, tn, tm):
    return np.where(x[:, W] >= WG, x[:, N] >= tn, x[:, N] >= tm)


def cover(x, small, level, t):
    if level == 1:
        return nude_rule(x, t["t_nude"], t["t_nude_no_woman"])
    c = nude_rule(x, t["t_nude_l2"], t["t_nude_no_woman_l2"]) | ((x[:, W] >= GW) & (x[:, G] >= np.where(small, max(t["t_strong"], t["t_strong_small"]), t["t_strong"])))
    return c if level == 2 else c | ((x[:, W] >= WG) & ((x[:, R] >= t["t_reveal"]) | (x[:, C] >= t["t_casual"])))


def floor3(v):
    return float(np.floor(v * 1000) / 1000)


def fit1(x, small, g, mode, t):
    best = None
    for tn in GRID:
        for tm in GRID[GRID >= tn]:
            c = nude_rule(x, tn, tm)
            if c[g["nude"]].mean() >= mode["nude1"] - 1e-9:
                v = c[g["notnude"]].mean() + on_apps(1, dict(t_nude=tn, t_nude_no_woman=tm))
                if best is None or v < best[0]:
                    best = (v, tn, tm)
    return dict(t_nude=float(best[1]), t_nude_no_woman=float(best[2]))


def fit2(x, small, g, mode, t):
    s = np.where((x[:, W] >= GW) & ~(small & (x[:, G] < mode["small"])), x[:, G], 0)

    def highest(pos, rec, by):
        k = int(np.ceil(rec * pos.sum() - 1e-9)) - int((pos & by).sum())
        left = np.sort(s[pos & ~by])[::-1]
        return 0.95 if k <= 0 else floor3(left[k - 1]) if k <= len(left) else 0.0
    best = None
    for tn in GRID:  # may be lower than at level 1: one nude photo with a low `strong` would otherwise pull t_strong down for everybody
        for tm in GRID[GRID >= tn]:
            by = nude_rule(x, tn, tm)
            ts = min(highest(g["strong"], mode["strong"], by), highest(g["nude"], mode["nude2"], by))
            if ts > 0:
                v = (by | (s >= ts))[g["annoy"]].mean() + on_apps(2, dict(t_nude_l2=tn, t_nude_no_woman_l2=tm, t_strong=ts, t_strong_small=ts))
                if best is None or v < best[0]:
                    best = (v, tn, tm, ts)
    return dict(t_nude_l2=float(best[1]), t_nude_no_woman_l2=float(best[2]), t_strong=best[3], t_strong_small=float(max(mode["small"], best[3])))


def fit3(x, small, g, mode, t):
    base, best = cover(x, small, 2, t), None
    grid = np.unique(np.round(np.concatenate([np.arange(.02, .2, .01), np.arange(.2, .98, .02)]), 3))
    for tr in grid:
        r = base | ((x[:, W] >= WG) & (x[:, R] >= tr))
        for tc in grid:
            c = r | ((x[:, W] >= WG) & (x[:, C] >= tc))
            if c[g["l3"]].mean() >= mode["l3"] - 1e-9 and (best is None or c[g["annoy3"]].mean() < best[0] - 1e-9):
                best = (c[g["annoy3"]].mean(), tr, tc)
    return dict(t_reveal=float(best[1]), t_casual=float(best[2]))


def looked(x0, mean, small, level, t):
    """The app's decision with the second view (second_look.views in one line): sure at once, or not sure and covered by the mean of the two views."""
    return cover(x0, small, level, moved(t, MARGIN)) | (cover(x0, small, level, moved(t, -MARGIN)) & cover(mean, small, level, t))


STEPS = {1: dict(t_nude=(8, .15), t_nude_no_woman=(8, .15)), 2: dict(t_nude_l2=(6, .15), t_nude_no_woman_l2=(6, .15), t_strong=(8, .1)), 3: dict(t_reveal=(7, .15), t_casual=(7, .15))}  # tried around the start: steps, log-odds


def fit_views(x0, x1, small, g, mode, rounds=4):
    """Level by level (level 3 stands on level 2's thresholds). With the second view, which regions get it depends on the thresholds: fit, look again, fit again, and then try the thresholds around the best round
    with the app's own rule: the fewest needless covers that keep every recall. (Until 25 Dec 2026 the best round for all levels together was taken: level 2 paid for level 3's luck.)"""
    t, mean = {k: 0.5 for k in KEYS}, None if x1 is None else sg((lg(x0) + lg(x1)) / 2)
    for level, f, bad, goals in ((1, fit1, "notnude", (("nude", "nude1"),)), (2, fit2, "annoy", (("nude", "nude2"), ("strong", "strong"))), (3, fit3, "annoy3", (("l3", "l3"),))):
        new, best = f(x0, small, g, mode, t), None
        if x1 is None:
            t.update(new)
            continue

        def cost(q):
            c = looked(x0, mean, small, level, q)
            return 1000 * sum(max(0.0, mode[goal] - 1e-9 - c[g[n]].mean()) for n, goal in goals) + c[g[bad]].mean() + on_apps(level, q)
        for _ in range(rounds):
            t.update(new)
            v = cost(t)
            if best is None or v < best[0]:
                best = (v, dict(t))
            new = f(views(cover, x0, x1, small, t)[0][level], small, g, mode, t)
        keys, start = list(STEPS[level]), best[1]
        tries = [np.unique(np.round(sg(lg(start[k]) + np.arange(-n, n + 1) * d), 4)) for k, (n, d) in STEPS[level].items()]
        for vals in itertools.product(*tries):
            q = dict(start, **dict(zip(keys, map(float, vals))))
            if level == 2:
                q["t_strong_small"] = max(mode["small"], q["t_strong"])
            if level < 3 and q[keys[1]] < q[keys[0]]:
                continue
            v = cost(q)
            if v < best[0] - 1e-9:
                best = (v, q)
        t = best[1]
    return {k: round(v, 4) for k, v in t.items()}


def clamp(out):
    """ModestyThresholds.load: strict never looser than balanced, relaxed never stricter."""
    b = out["balanced"]
    return dict(strict={k: min(v, b[k]) for k, v in out["strict"].items()}, balanced=b, relaxed={k: max(v, b[k]) for k, v in out["relaxed"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--look", action="store_true", help="a second view for close decisions; needs ml/second_look.py's scores")
    ap.add_argument("--inset", type=float, default=INSET, help="of the second view")
    ap.add_argument("--folds", action="store_true")
    ap.add_argument("--compare", default="", help="the model that is in the app: with its own sidecar")
    ap.add_argument("--sidecar", default="apps/android-spike/app/src/main/assets/modesty_320.json", help="thresholds of --compare")
    ap.add_argument("--apps", default="", metavar="CKPT", help="the model's weights: count its covers on app screens too (needs ml/out/app_feats/feats.npz of its trunk)")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--write", default="")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(MANIFEST, encoding="utf-8")]
    cat = np.array([r["cat"] for r in rows])
    phone = np.isin([r["set"] for r in rows], ("phone4", "phone"))
    lab = lambda k: np.array([-1 if r["labels"].get(k) is None else r["labels"][k] for r in rows])  # noqa: E731
    sizes = "ml/out/locked_v7_sizes.json"
    if not os.path.exists(sizes):
        from PIL import Image
        json.dump({r["sha1"]: max(Image.open(r["path"]).size) for r, p in zip(rows, phone) if p}, open(sizes, "w"))
    size = json.load(open(sizes))
    # SMALL_PX is in the phone's pixels; the crops were cut from half-size screens, except the first Instagram dump (until 24 Dec 2026 this compared the stored
    # size, so regions of up to 604 px got the small regions' threshold and every number below was too low: beta7 was shipped with t_strong .265 because of it)
    small = np.array([p and size[r["sha1"]] * (1 if "/label_set/img/instagram_" in r["path"] else 2) <= SMALL_PX for r, p in zip(rows, phone)])
    crowd = np.array([r.get("slice") == "crowd" for r in rows])  # tiny people: levels 1 and 2 only (locked test v11)
    g = dict(nude=lab("t_nude") == 1, notnude=(lab("t_nude") == 0) & ((lab("t_strong") >= 0) | (cat == "nude_neg")), strong=phone & (cat == "l2_strong"),
             l3=phone & ~crowd & np.isin(cat, ("shoulders", "level3_only")), annoy=phone & np.isin(cat, ANNOY), annoy3=phone & ~crowd & np.isin(cat, ANNOY))

    def table(tag, by_level):
        for level, c in by_level.items():
            f = lambda m: 100 * c[m].mean()  # noqa: E731
            here = phone & ~crowd if level == 3 else phone
            print(f"  {tag:18s} level {level}: nudity {f(g['nude']):5.1f} | level-2 content {f(g['strong']):5.1f} (small {f(g['strong'] & small):5.1f}) | level-3 content {f(g['l3']):5.1f} | "
                  f"needless on phone {f(g['annoy3' if level == 3 else 'annoy']):5.1f} (no person {f(here & (cat == 'no_person')):4.1f}, modest {f(here & (cat == 'modest_woman')):4.1f}, man {f(here & (cat == 'man')):4.1f})"
                  + (f" | of what is not nude {f(g['notnude']):4.1f}" if level == 1 else ""))
    get = lambda n, f=None: (lambda s: np.array([s[r["sha1"]] for r in rows], float)[:, :6])(json.load(open(f, encoding="utf-8")) if f else load(n))  # noqa: E731
    full = lambda t, x0, x1: {k: cover(x, small, k, t) for k, x in views(cover, x0, x1, small, t)[0].items()}  # noqa: E731
    if a.compare:
        side = json.load(open(a.sidecar, encoding="utf-8"))
        look = side["thresholds"].get("look_inset", 0)
        old = clamp(dict(balanced={k: v for k, v in side["thresholds"].items() if k in KEYS}, **{n: side["presets"][n] for n in ("strict", "relaxed")}))
        print(f"{a.compare}, in the app until now" + (f", second view {look}" if look else ""))
        for name in MODES:
            table(name, full(old[name], get(a.compare), get(a.compare, cache(a.compare, look)) if look else None))
    global APPS
    APPS = load_apps(a.apps) if a.apps else None
    x, near = get(a.model), get(a.model, cache(a.model, a.inset)) if a.look else None
    out = clamp({name: fit_views(x, near, small, g, mode) for name, mode in MODES.items()})
    print(f"{a.model}" + (", with a second view for close decisions" if a.look else ""))
    for name in MODES:
        print(f"{name}: {out[name]}" + (f" | looked at twice, of the phone's regions: {[round(100 * float(c[phone].mean())) for c in views(cover, x, near, small, out[name])[1].values()]}% at levels 1, 2, 3" if a.look else ""))
        table(name, full(out[name], x, near))
    if a.folds:
        fold, c = grouped_folds(rows, 5, seed=5), {name: {k: np.zeros(len(rows), bool) for k in (1, 2, 3)} for name in MODES}
        for k in range(5):
            tr = fold != k
            t = clamp({name: fit_views(x[tr], None if near is None else near[tr], small[tr], {n: v[tr] for n, v in g.items()}, mode) for name, mode in MODES.items()})
            for name in MODES:
                for level, v in full(t[name], x, near).items():
                    c[name][level][~tr] = v[~tr]
        print("five folds (thresholds from four, numbers from the fifth):")
        for name in MODES:
            table(name, c[name])
    sure = [(t, 100 * (x[g["nude"], N] >= t).mean(), 100 * (x[g["notnude"], N] >= t).mean()) for t in (.7, .8, .9, .95)]
    print("sure nudity (long press only): threshold, share of nudity, share of what is not nude:", [tuple(round(v, 2) for v in s) for s in sure])
    if a.write:
        same = dict(look_inset=a.inset if a.look else 0.0, look_margin=MARGIN, t_woman=2.0, t_manpart=2.0, t_casual_at_l2=2.0, t_nude_sure=0.9, t_nude_person=0.0, t_woman_seen=WG, t_small_child=0.8)  # level 4 and men are gone; the person gate is replaced by t_nude_no_woman
        json.dump(dict(model=a.model, ckpt=a.ckpt, eval_part=f"{os.path.basename(MANIFEST)[:-6]}, all rows", thresholds=dict(out["balanced"], **same), presets={k: out[k] for k in ("strict", "relaxed")}, note=a.note),
                  open(a.write, "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
        print("written:", a.write)


if __name__ == "__main__":
    main()
