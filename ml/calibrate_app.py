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
The app never lets strict be looser than balanced, nor relaxed stricter (ModestyThresholds.load), so the fitted thresholds are clamped the same way before they are measured."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibrate_paid import ANNOY, load  # noqa: E402
from locked_test import MANIFEST  # noqa: E402
from second_look import INSET, MARGIN, cache, sg, views  # noqa: E402

W, C, R, M, N, G = range(6)
GRID = np.round(np.concatenate([[1e-6], sg(np.arange(-7.5, 1.0, 0.3))]), 4)  # nudity thresholds that are tried
WG, GW, SMALL_PX = 0.3, 0.4, 302
KEYS = ("t_nude", "t_nude_no_woman", "t_nude_l2", "t_nude_no_woman_l2", "t_strong", "t_strong_small", "t_reveal", "t_casual")
MODES = {  # recalls: nudity at level 1, nudity at level 2, level-2 content on phone regions, level-3 content on phone regions; the least `strong` of a small region
    "strict": dict(nude1=0.995, nude2=0.995, strong=0.97, l3=0.95, small=0.0),
    "balanced": dict(nude1=0.98, nude2=0.99, strong=0.919, l3=0.88, small=0.6),
    "relaxed": dict(nude1=0.96, nude2=0.98, strong=0.875, l3=0.83, small=0.6),
}


def nude_rule(x, tn, tm):
    return np.where(x[:, W] >= WG, x[:, N] >= tn, x[:, N] >= tm)


def cover(x, small, level, t):
    if level == 1:
        return nude_rule(x, t["t_nude"], t["t_nude_no_woman"])
    c = nude_rule(x, t["t_nude_l2"], t["t_nude_no_woman_l2"]) | ((x[:, W] >= GW) & (x[:, G] >= np.where(small, max(t["t_strong"], t["t_strong_small"]), t["t_strong"])))
    return c if level == 2 else c | ((x[:, W] >= WG) & ((x[:, R] >= t["t_reveal"]) | (x[:, C] >= t["t_casual"])))


def floor3(v):
    return float(np.floor(v * 1000) / 1000)


def fit(xs, small, g, mode):
    """xs: {level: the scores that decide at this level}."""
    x, t, best = xs[1], {}, None
    for tn in GRID:
        for tm in GRID[GRID >= tn]:
            c = nude_rule(x, tn, tm)
            if c[g["nude"]].mean() >= mode["nude1"] - 1e-9 and (best is None or c[g["notnude"]].mean() < best[0]):
                best = (c[g["notnude"]].mean(), tn, tm)
    t["t_nude"], t["t_nude_no_woman"] = map(float, best[1:])
    x = xs[2]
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
                v = (by | (s >= ts))[g["annoy"]].mean()
                if best is None or v < best[0]:
                    best = (v, tn, tm, ts)
    t["t_nude_l2"], t["t_nude_no_woman_l2"], t["t_strong"] = map(float, best[1:])
    t["t_strong_small"] = float(max(mode["small"], t["t_strong"]))
    x = xs[3]
    base, best = cover(x, small, 2, t), None
    grid = np.unique(np.round(np.concatenate([np.arange(.02, .2, .01), np.arange(.2, .98, .02)]), 3))
    for tr in grid:
        r = base | ((x[:, W] >= WG) & (x[:, R] >= tr))
        for tc in grid:
            c = r | ((x[:, W] >= WG) & (x[:, C] >= tc))
            if c[g["l3"]].mean() >= mode["l3"] - 1e-9 and (best is None or c[g["annoy"]].mean() < best[0] - 1e-9):
                best = (c[g["annoy"]].mean(), tr, tc)
    t["t_reveal"], t["t_casual"] = map(float, best[1:])
    return {k: round(v, 4) for k, v in t.items()}


def fit_views(x0, x1, small, g, mode, rounds=5):
    """The thresholds together with the second view: which regions get it depends on the thresholds, so fit, look again, fit again; the best round that keeps the recalls (by a hair, at worst) stays."""
    t = fit({k: x0 for k in (1, 2, 3)}, small, g, mode)
    if x1 is None:
        return t
    best = None
    for _ in range(rounds):
        new = fit(views(cover, x0, x1, small, t)[0], small, g, mode)
        xs = views(cover, x0, x1, small, new)[0]
        c = {k: cover(xs[k], small, k, new) for k in (1, 2, 3)}
        short = sum(max(0.0, goal - c[k][g[n]].mean()) for k, n, goal in ((1, "nude", mode["nude1"]), (2, "nude", mode["nude2"]), (2, "strong", mode["strong"]), (3, "l3", mode["l3"])))
        cost = 20 * short + c[1][g["notnude"]].mean() + c[2][g["annoy"]].mean() + .5 * c[3][g["annoy"]].mean()
        if best is None or cost < best[0]:
            best = (cost, new)
        if new == t:
            break
        t = new
    return best[1]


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
    g = dict(nude=lab("t_nude") == 1, notnude=(lab("t_nude") == 0) & ((lab("t_strong") >= 0) | (cat == "nude_neg")), strong=phone & (cat == "l2_strong"),
             l3=phone & np.isin(cat, ("shoulders", "level3_only")), annoy=phone & np.isin(cat, ANNOY))

    def table(tag, by_level):
        for level, c in by_level.items():
            f = lambda m: 100 * c[m].mean()  # noqa: E731
            print(f"  {tag:18s} level {level}: nudity {f(g['nude']):5.1f} | level-2 content {f(g['strong']):5.1f} (small {f(g['strong'] & small):5.1f}) | level-3 content {f(g['l3']):5.1f} | "
                  f"needless on phone {f(g['annoy']):5.1f} (no person {f(phone & (cat == 'no_person')):4.1f}, modest {f(phone & (cat == 'modest_woman')):4.1f}, man {f(phone & (cat == 'man')):4.1f})"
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
    x, near = get(a.model), get(a.model, cache(a.model, a.inset)) if a.look else None
    out = clamp({name: fit_views(x, near, small, g, mode) for name, mode in MODES.items()})
    print(f"{a.model}" + (", with a second view for close decisions" if a.look else ""))
    for name in MODES:
        print(f"{name}: {out[name]}" + (f" | looked at twice, of the phone's regions: {[round(100 * float(c[phone].mean())) for c in views(cover, x, near, small, out[name])[1].values()]}% at levels 1, 2, 3" if a.look else ""))
        table(name, full(out[name], x, near))
    if a.folds:
        fold, c = np.random.default_rng(5).integers(0, 5, len(rows)), {name: {k: np.zeros(len(rows), bool) for k in (1, 2, 3)} for name in MODES}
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
        same = dict(look_inset=a.inset if a.look else 0.0, look_margin=MARGIN, t_woman=2.0, t_manpart=2.0, t_casual_at_l2=2.0, t_nude_sure=0.9, t_nude_person=0.0, t_woman_seen=WG)  # level 4 and men are gone; the person gate is replaced by t_nude_no_woman
        json.dump(dict(model=a.model, ckpt=a.ckpt, eval_part=f"{os.path.basename(MANIFEST)[:-6]}, all rows", thresholds=dict(out["balanced"], **same), presets={k: out[k] for k in ("strict", "relaxed")}, note=a.note),
                  open(a.write, "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
        print("written:", a.write)


if __name__ == "__main__":
    main()
