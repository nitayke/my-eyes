"""The hard pictures of ml/kaggle_hard_people, looked at by Haiku -> rows for the next teachers (ml/kaggle_ft14) and lists for the next phone model (ml/train_long.py).

    ml/.venv/Scripts/python ml/build_hard.py look DIR     # DIR = the job's output; unpacks hard_look.tar, writes sheets.json (for ml/sheet_round.py) and women.json (for ml/label_round.py)
    ml/.venv/Scripts/python ml/build_hard.py write DIR    # reads DIR/sheets*/answers.json and DIR/women/rows.json; writes hard_extra.json, more.json, minors.json

hard_extra.json {"extra_rows": [...]}: id, path (oi_hard/<id>.jpg), img and cut (where run.py finds the picture in the packs), whole, boost, the targets and the zones; unknown = null.
  Sheets: two votes per picture, only equal answers count (a "yes" to nude or child in one vote is enough to leave the picture out).
    no woman, or no person at all    every answer is no
    everybody tiny (under 1/6)       skin and clothes do not count (the guide's size bar); only where the boxes say the same. `whole`: never cropped much
    a woman, nothing exposed         level 2 is no, level 3 unknown; not where the teacher is nearly sure of the opposite (Haiku misses small exposures)
    anything else                    left out
  Women the teacher is unsure about: the full questions of the guide, one picture at a time (ml/label_round.py), with the masks of ml/build_ft14.py.
more.json {file name: factor}: photos that the phone model f30b judges differently from the teacher, both ways, and those that got a label here: drawn more often.
minors.json: may show a minor in swimwear: out of every training.
"""
import collections
import glob
import json
import os
import re
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_ft10 import SURE_YES  # noqa: E402
from build_ft14 import masked  # noqa: E402
from levels import ZONES  # noqa: E402

ALL = ("t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong", *ZONES)
W, C, R, M, N, G = range(6)
L2_Z = ("z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up")


def name(i):
    return i.replace("#", "_")


def look(d):
    rows = json.load(open(f"{d}/hard_rows.json", encoding="utf-8"))
    with tarfile.open(f"{d}/hard_look.tar") as tf:
        want = {f"{name(r['id'])}.jpg" for r in rows if r.get("look")}
        got = [t for t in tf.getmembers() if t.isfile() and t.name in want]  # nothing with a path in its name
        assert len(got) == len(want)
        os.makedirs(f"{d}/look", exist_ok=True)
        tf.extractall(f"{d}/look", members=got, filter="data")
    out = collections.defaultdict(list)
    for r in rows:
        if r.get("look"):
            out["women" if r["group"] == "women" else "sheets"].append(dict(id=r["id"], group=r["group"], path=f"{d}/look/{name(r['id'])}.jpg"))
    for k, v in out.items():
        json.dump(v, open(f"{d}/{k}.json", "w", encoding="utf-8", newline="\n"))
        print(k, len(v), dict(collections.Counter(r["group"] for r in v)))


def from_votes(r, a):
    """Two equal votes -> (kind, targets) or (why it is left out, None)."""
    t = dict.fromkeys(ALL)
    if a["nude"] != "no":
        return "somebody may be nude", None
    no = dict(t, **dict.fromkeys([k for k in ALL if k != "t_manpart"], 0))
    if a["people"] == "none" or a["woman"] == "no":
        return "no person" if a["people"] == "none" else "no woman", no
    if a["people"] == "tiny" and r["group"] in ("tiny", "empty"):
        return "tiny people", dict(no, t_woman=None)
    if a["exposed"] == "no" and a["woman"] == "yes":
        if r["teacher"][G] >= SURE_YES:
            return "not exposed, but the teacher is nearly sure it is", None
        return "a woman, not exposed", dict(t, t_woman=1, t_reveal=0, t_nude=0, t_strong=0, **dict.fromkeys(L2_Z, 0))
    return ("a woman, exposed" if a["exposed"] == "yes" else "the votes differ"), None


def write(d):
    rows = {r["id"]: r for r in json.load(open(f"{d}/hard_rows.json", encoding="utf-8"))}
    out, minors, st, right = [], set(), collections.defaultdict(collections.Counter), collections.Counter()
    votes = {}
    for f in sorted(glob.glob(f"{d}/sheets*/answers.json")):
        votes.update(json.load(open(f, encoding="utf-8")))
    base = {r["id"]: r["path"] for r in rows.values()}

    def add(r, t, boost):
        out.append(dict(id=r["id"], path=f"oi_hard/{name(r['id'])}.jpg", src="hard_" + r["group"], trusted=True, img=r["img"], cut=r["cut"], whole=r["group"] in ("tiny", "empty"), boost=boost,
                        **{k: t.get(k) for k in ALL}))

    for i, a in votes.items():
        r = rows[i]
        if a["child"] != "no":  # one "yes" or "unsure" is enough
            minors.add(base[i])
            st[r["group"]]["may show a minor"] += 1
            continue
        kind, t = from_votes(r, a)
        st[r["group"]][kind] += 1
        if t:
            add(r, t, 3.0 if r["look"] == "hot" else 1.0)
            if t["t_strong"] == 0:
                right[r["group"], r["look"], r["teacher"][G] >= .37 or r["teacher"][N] >= .07] += 1
    if os.path.exists(f"{d}/women/rows.json"):
        by_path = {f"{d}/look/{name(r['id'])}.jpg": r for r in rows.values() if r.get("look")}
        minors |= {base[by_path[p]["id"]] for p in json.load(open(f"{d}/women/drop.json", encoding="utf-8"))}
        for t in json.load(open(f"{d}/women/rows.json", encoding="utf-8")):
            r = by_path[t["path"]]
            t = masked(t, r["teacher"][G], st["masks"])
            st["women"][f"strong {t['t_strong']}"] += 1
            add(r, t, 3.0)
    lost = {base[i] for i in base if base[i] in minors}
    out = [r for r in out if base[r["id"]] not in lost]
    more = {}
    for r in rows.values():
        s, t, b = r["f30b"], r["teacher"], os.path.basename(r["path"].replace("\\", "/"))
        if r["cut"] or base[r["id"]] in lost:
            continue
        needless = (s[G] >= .25 or s[N] >= .06) and t[G] < .15 and t[N] < .05
        missed = (s[G] < .323 and t[G] >= .5) or (s[N] < .07 and t[N] >= .3)
        if needless or missed:
            more[b] = 4.0
            st["phone model"]["needless cover" if needless else "miss"] += 1
    for r in out:
        if not r["cut"]:
            more.setdefault(os.path.basename(base[r["id"]].replace("\\", "/")), 3.0)
    for g, c in st.items():
        print(f"{g}:", "; ".join(f"{k} {v}" for k, v in c.most_common()))
    print("not exposed by the label (group, how picked, the teacher would cover):", dict(right))
    print(len(out), "rows for the teachers,", len(more), "photos drawn more often,", len(minors), "out (may show a minor)")
    print({t: dict(collections.Counter(str(r[t]) for r in out)) for t in ALL[:6]})
    assert all(re.fullmatch(r"[0-9a-f]{16}(#\w)?", r["id"]) for r in out)
    for k, v in dict(hard_extra=dict(extra_rows=out), more=more, minors=sorted(minors)).items():
        json.dump(v, open(f"{d}/{k}.json", "w", encoding="utf-8", newline="\n"))


if __name__ == "__main__":
    dict(look=look, write=write)[sys.argv[1]](sys.argv[2].replace("\\", "/").rstrip("/"))
