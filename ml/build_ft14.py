"""Labels for the next teachers (ft14 and on) = ft12's labels (ml/build_ft10.py) + the round of 24 Dec 2026 on phone regions (ml/out/label_e, ml/label_round.py)
+ the last 242 phone regions at the border of level 3 (ml/out/label_g, 25 Dec).

    ml/.venv/Scripts/python ml/build_ft14.py            # counts only
    ml/.venv/Scripts/python ml/build_ft14.py --write    # ml/out/ft14_inputs/ft14_extra.json, same fields as ft10_extra.json
"The teachers" = the average of the five (ml/out/f30/phone_todo.npz). One vote of Haiku per region, with the masks that were measured on 24 Dec (RESULTS.md):
  - "exposed" only through a small cleft or back where the teachers are sure it is not -> unknown;
  - Haiku's "not exposed" where the teachers are nearly sure it is -> unknown (it misses small exposures);
  - its neckline on a bare-shoulder top -> unknown.
Then ml/out/label_f (guide v7, 24 Dec evening): 319 regions whose older label counted a woman although the description names only parts of a body. "No woman" (nothing tells that it is one) replaces
the older label as it is; where both see a woman and disagree on level 2, that answer becomes unknown.
Group "second" = regions that had a label which the teachers contradict: two votes of three. Where the second label agrees with the teachers it replaces the first one.
"""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_ft10 import BOOST, L2, SURE_NO, SURE_YES  # noqa: E402
from levels import ZONES, to_v8, to_v9  # noqa: E402
from locked_test import locked_paths_and_hashes, sha1  # noqa: E402

ROUNDS, LIMBS, OUT = ("ml/out/label_e", "ml/out/label_g"), "ml/out/label_f", "ml/out/ft14_inputs"
KEEP = ("path", "src", "trusted", "leggings", "t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong", *ZONES)


def masked(r, s, st):
    """The weak answers of one Haiku label become unknown; s = the teachers' strong score."""
    why = [z for z in L2 if r.get(z) == 1]
    if r["t_strong"] == 1 and s < SURE_NO and not r["t_nude"] and set(why) <= {"z_breast", "z_back"}:
        r.update(dict.fromkeys(["t_strong", *why]))
        st["masked: exposed only by a small cleft or back, the teachers say no"] += 1
    elif r["t_strong"] == 0 and s >= SURE_YES:
        r.update(dict.fromkeys(["t_strong", *L2]))
        st["masked: not exposed, the teachers nearly sure it is"] += 1
    if r["z_shoulder"] == 1 and r["z_chest"] == 0:
        r["z_chest"] = None
        if not (r["z_knee"] or r["leggings"]):
            r["t_casual"] = None
        st["masked: neckline on a bare-shoulder top"] += 1
    return r


def main():
    d = json.load(open("ml/out/ft10_inputs/ft10_extra.json", encoding="utf-8"))
    old = {r["path"]: r for r in d["extra_rows"]}
    z = np.load("ml/out/f30/phone_todo.npz")
    strong = {str(p): float(t[5]) for p, t in zip(z["paths"], z["t"])}
    lp, lh = locked_paths_and_hashes()
    st, add = collections.Counter(), []
    for r in [r for q in ROUNDS for r in json.load(open(f"{q}/rows.json", encoding="utf-8"))]:
        p = r["path"]
        if p in lp or sha1(p) in lh:
            sys.exit(f"locked test image in the training rows: {p}")
        s = strong[p]
        if r["group"] == "second":
            first = old[p]
            if first["t_strong"] == r["t_strong"]:
                st[f"second label agrees with the first ({r['t_strong']}), kept"] += 1
            elif (s >= 0.37) == (r["t_strong"] == 1):
                old[p] = {k: r.get(k) for k in KEEP}
                st[f"second label agrees with the teachers, replaced by {r['t_strong']}"] += 1
            continue
        r = masked(r, s, st)
        if p in old:
            sys.exit(f"has a label already: {p}")
        add.append({k: r.get(k) for k in KEEP})
        st["new, the teachers would cover it and the label says no"] += s >= 0.37 and r["t_strong"] == 0
        st["new, exposed and the teachers would not cover it"] += s < 0.37 and r["t_strong"] == 1
    new = {r["path"]: r for r in add}
    for r in json.load(open(f"{LIMBS}/rows.json", encoding="utf-8")):
        p = r["path"]
        where = new if p in new else old
        first, r = where[p], {k: r.get(k) for k in KEEP}
        if r["t_woman"] == 0:
            st["guide v7: no clue that it is a woman, was " + ("level 2" if first["t_strong"] else "level 3" if first["t_casual"] else "unknown or not exposed")] += 1
        elif first["t_strong"] != r["t_strong"]:
            r.update(dict.fromkeys(["t_strong", *L2]))
            st["guide v7: a woman, the two labels disagree on level 2 -> unknown"] += 1
        where[p] = r
    add = list(new.values())
    guide = next((v.split("=", 1)[1] for v in sys.argv if v.startswith("--guide=")), os.environ.get("GUIDE", "v8"))
    conv = to_v9 if guide == "v9" else to_v8
    drop = sorted(set(d["drop"]) | {p for q in (*ROUNDS, LIMBS) for p in json.load(open(f"{q}/drop.json", encoding="utf-8"))})
    rows = [conv(r) for r in list(old.values()) + add if r["path"] not in set(drop)]
    print(f"(guide {guide})", len(d["extra_rows"]), "rows before,", len(rows), "now;", len(drop), "dropped (were", len(d["drop"]), ")")
    for k, v in sorted(st.items()):
        print(f"  {k}: {v}")
    print({t: dict(collections.Counter(str(r.get(t)) for r in add)) for t in KEEP[4:10]})
    if "--write" in sys.argv:
        os.makedirs(OUT, exist_ok=True)
        json.dump(dict(extra_rows=rows, mask_casual=d["mask_casual"], boost={r["path"]: BOOST for r in rows}, drop=drop), open(f"{OUT}/ft14_extra.json", "w", encoding="utf-8", newline="\n"))
        print("written", os.path.getsize(f"{OUT}/ft14_extra.json") // 1024, "KB")


if __name__ == "__main__":
    main()
