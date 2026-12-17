"""Calibrate the app's COMBINED cover rule (FilterService.why()), not each head alone.

    ml/.venv/Scripts/python -I ml/calibrate_rule.py ml/out/full_f10/out/best.pt [--rescore] [--with-casual]

The app covers at level 1 when nude >= t_nude, and at level 2 when ANY of nude / strong / reveal / casual-at-L2
passes. calibrate.py picks each threshold alone on web crops, so the union covers more than any single head
promises. Here the whole vector is grid-searched on dev only:
  - L1 recall: nudeall dev (nude_test + explicit_test, 262 nude) + feed dev nude (37).
  - L2 recall, annoying covers, and pure-L3 (short sleeves / casual, non-revealing) covers: the labeled phone
    regions (all dev, ml/phone_split.json; 121 L2 positives, 27 pure-L3) and feed dev (214 L2, 9 pure-L3).
    By default t_casual_at_l2 is disabled (2.0) so level 2 does not cover clear level-3 shirts; pass --with-casual
    to include it in the search. The objective minimizes pooled annoying rate + 0.5 * pooled pure-L3 cover rate.
Scores are cached in ml/out/calib_<model>.npz. Prints, for each L1 recall floor and L2 recall target, the best
vector and its numbers per set. Choose on that; nothing is written.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS, explicit_test, feed_test, nude_test  # noqa: E402
from levels import targets  # noqa: E402
from phone_eval import student  # noqa: E402
from train_student import evaluate, load_net  # noqa: E402

CKPT = sys.argv[1]
SETS = ["apps/android-spike/tools/build/label_set", "apps/android-spike/tools/build/label_set_r3"]
CACHE = f"ml/out/calib_{os.path.basename(os.path.dirname(os.path.dirname(CKPT)))}.npz"
J = {t: TARGETS.index(t) for t in ("t_woman", "t_casual", "t_reveal", "t_nude", "t_strong")}


def phone_rows():
    H, IMG = {}, {}
    for D in SETS:
        for l in open(f"{D}/labels_v4.jsonl", encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                H[r["id"]], IMG[r["id"]] = r, f"{D}/img/{r['id']}.jpg"
    rows = []
    for i, a in H.items():
        t = targets(a)
        if t is None and a.get("unreadable") and a.get("woman_visible", "none") == "none" and not a.get("man_visible"):
            t = dict(t_woman=0, t_casual=0, t_reveal=0, t_manpart=0, t_nude=0, t_strong=0)
        if t is not None:
            rows.append((IMG[i], t))
    return rows


def score():
    if os.path.exists(CACHE) and "--rescore" not in sys.argv:
        return dict(np.load(CACHE))
    out = {}
    pr = phone_rows()
    f = student(CKPT)
    out["ph_S"] = np.array([f(Image.open(p).convert("RGB")) for p, _ in pr])
    for t in ("t_woman", "t_casual", "t_reveal", "t_nude"):
        out["ph_" + t] = np.array([r[t] for _, r in pr], float)
    net = load_net(CKPT)
    for name, rows in (("na", nude_test() + explicit_test()), ("fd", feed_test())):
        _, p = evaluate(net, rows)
        out[name + "_S"] = p
        for t in ("t_woman", "t_casual", "t_reveal", "t_nude"):
            out[name + "_" + t] = np.array([np.nan if r.get(t) is None else r[t] for r in rows], float)
    np.savez(CACHE, **out)
    return out


d = score()
G = np.round(np.arange(0.05, 0.96, 0.05), 2)


def heads(k):
    S = d[k + "_S"]
    return {t: S[:, j] for t, j in J.items()}


ph, na, fd = heads("ph"), heads("na"), heads("fd")
# Phone: L2 positive = t_reveal label (nudity implies it there); annoying as in phone_label_eval.py.
ph_y2 = d["ph_t_reveal"] == 1
ph_l3 = (~ph_y2) & (d["ph_t_casual"] == 1)
ph_ann = ~ph_y2 & ((d["ph_t_woman"] == 0) | (d["ph_t_casual"] == 0))
ph_nonnude = d["ph_t_nude"] == 0
fd_y2 = (np.nan_to_num(d["fd_t_reveal"]) == 1) | (np.nan_to_num(d["fd_t_nude"]) == 1)
fd_l3 = (~fd_y2) & (np.nan_to_num(d["fd_t_casual"]) == 1) & ~np.isnan(d["fd_t_reveal"])
fd_ann = ~fd_y2 & ((np.nan_to_num(d["fd_t_woman"], nan=1) == 0) | (np.nan_to_num(d["fd_t_casual"], nan=1) == 0)) \
    & ~np.isnan(d["fd_t_reveal"])
l1_s = np.concatenate([na["t_nude"][d["na_t_nude"] == 1], fd["t_nude"][d["fd_t_nude"] == 1]])
na_neg = d["na_t_nude"] == 0  # hard negatives of the nudity sets (bikini, shirtless men, lingerie...)
print(f"cache {CACHE} | phone {len(ph_y2)} (L2 pos {ph_y2.sum()}, pureL3 {ph_l3.sum()}, annoying {ph_ann.sum()}) | "
      f"feed dev L2 pos {fd_y2.sum()} pureL3 {fd_l3.sum()} annoying {fd_ann.sum()} | L1 pos {len(l1_s)} | "
      f"nudity hard negatives {na_neg.sum()}")

print("\nLevel 1 (t_nude alone):  thr  L1 recall | covers on: nudity hard negs, phone non-nude, feed annoying")
for tn in G:
    print(f"  {tn:.2f}  {(l1_s >= tn).mean():6.1%} | {(na['t_nude'][na_neg] >= tn).mean():5.1%}  "
          f"{(ph['t_nude'][ph_nonnude] >= tn).mean():5.1%}  {(fd['t_nude'][fd_ann] >= tn).mean():5.1%}")


def cover2(h, tn, ts, tr, tc):
    return (h["t_nude"] >= tn) | (h["t_strong"] >= ts) | (h["t_reveal"] >= tr) | (h["t_casual"] >= tc)


TC_GRID = list(G) + [2.0] if "--with-casual" in sys.argv else [2.0]
L3_W = 0.5  # weight of pooled pure-L3 cover rate relative to pooled annoying rate


def best_l2(tn, target):
    """Lowest (pooled annoying + L3_W * pooled pure-L3) with BOTH phone and feed L2 recall >= target."""
    best = None
    for ts in G:
        for tr in G:
            for tc in TC_GRID:
                cp, cf = cover2(ph, tn, ts, tr, tc), cover2(fd, tn, ts, tr, tc)
                rp, rf = cp[ph_y2].mean(), cf[fd_y2].mean()
                if rp < target or rf < target:
                    continue
                a = (cp[ph_ann].sum() + cf[fd_ann].sum()) / (ph_ann.sum() + fd_ann.sum())
                l3 = (cp[ph_l3].sum() + cf[fd_l3].sum()) / (ph_l3.sum() + fd_l3.sum())
                cost = a + L3_W * l3
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, ts, tr, tc, rp, rf, cp[ph_ann].mean(), cf[fd_ann].mean(),
                            cp[ph_l3].mean(), cf[fd_l3].mean())
    return best


print(f"\nLevel 2 (union rule, casual_at_l2={'search' if '--with-casual' in sys.argv else 'off=2.0'}, l3_w={L3_W}): "
      "best vector per L1 floor and L2 recall target")
print("  L1 floor -> t_nude | L2 target | t_strong t_reveal t_casual_at_l2 | L2 recall phone/feed | "
      "annoying phone/feed | pureL3 phone/feed")
for floor in (0.99, 0.98, 0.97, 0.96, 0.95):
    ok = [t for t in G if (l1_s >= t).mean() >= floor]
    if not ok:
        print(f"  {floor:.0%}: not reachable (L1 recall at t_nude {G[0]:.2f} is {(l1_s >= G[0]).mean():.1%})")
        continue
    tn = max(ok)
    for target in (0.97, 0.95, 0.90, 0.85, 0.80, 0.75):
        b = best_l2(tn, target)
        if b is None:
            print(f"  {floor:.0%} -> {tn:.2f} | {target:.0%} | not reachable")
            continue
        _, ts, tr, tc, rp, rf, ap, af, l3p, l3f = b
        print(f"  {floor:.0%} -> {tn:.2f} | {target:.0%} | {ts:.2f} {tr:.2f} {tc:.2f} | {rp:.1%} / {rf:.1%} | "
              f"{ap:.1%} / {af:.1%} | {l3p:.1%} / {l3f:.1%}")

th = json.load(open("apps/android-spike/app/src/main/assets/modesty_320.json"))
for name, v in [("app balanced", th["thresholds"]), ("app strict", {**th["thresholds"], **th["presets"]["strict"]}),
                ("app relaxed", {**th["thresholds"], **th["presets"]["relaxed"]})]:
    tn, ts, tr, tc = v["t_nude"], v["t_strong"], v["t_reveal"], v["t_casual_at_l2"]
    cp, cf = cover2(ph, tn, ts, tr, tc), cover2(fd, tn, ts, tr, tc)
    print(f"\n{name}: nude {tn} strong {ts} reveal {tr} casual@L2 {tc} | L1 recall {(l1_s >= tn).mean():.1%} | "
          f"L2 recall phone {cp[ph_y2].mean():.1%} feed {cf[fd_y2].mean():.1%} | annoying phone {cp[ph_ann].mean():.1%} "
          f"feed {cf[fd_ann].mean():.1%} | pureL3 phone {cp[ph_l3].mean():.1%} feed {cf[fd_l3].mean():.1%}")
