"""The hard pictures of ml/kaggle_hard_people (and the limbs and app screens found the same way), looked at by Haiku -> rows for the next teachers (ml/kaggle_ft14) and lists for the next phone model (ml/train_long.py).

    ml/.venv/Scripts/python ml/build_hard.py look DIR         # DIR = the job's output; unpacks hard_look.tar, writes sheets.json (for ml/sheet_round.py) and single.json (for ml/label_round.py)
    ml/.venv/Scripts/python ml/build_hard.py write DIR ...    # one or more jobs; reads DIR/sheets*/answers.json and DIR/single*/rows.json; writes hard_extra.json, more.json, more_old.json, minors.json, held.json to ml/out/ft14_inputs

hard_extra.json {"extra_rows": [...]}: id, path (oi_hard/<id>.jpg), img and cut (where run.py finds the picture in the packs), whole, boost, the targets and the zones; unknown = null.
  Sheets: two votes per picture, only equal answers count (a "yes" to nude or child in one vote is enough to leave the picture out). Photos that Open Images has without a person ("nobody"): one vote, and only "none" counts.
    no woman, or no person at all    every answer is no
    everybody tiny (under 1/6)       skin and clothes do not count (the guide's size bar); only where the boxes say the same. `whole`: never cropped much
    drawn (cartoons, statues, posters; ml/kaggle_oi_fetch8; asked with sheet_round.py --art)   one vote, two where the teacher is sure of the opposite: a drawn or sculpted woman who is not exposed is a "no" for
                                     levels 1 and 2 (tiny ones too, `whole`); nude art and art in swimwear are left out
    a woman, nothing exposed         level 2 is no, level 3 unknown; not where the teacher is nearly sure of the opposite (Haiku misses small exposures), except the heads: their picture ends at the chin
    anything else                    left out
  Everything but the beaches and the heads: the full questions of the guide, one picture at a time (ml/label_round.py), as cheap as two votes on a sheet and far richer. The masks of ml/build_ft14.py only where the label
  sees a woman, or the photo has the box of one: "no woman" on men, heads and limbs is what these pictures are for (guide v7: a limb without a clue to its owner is not covered).
more.json {file name: factor}: photos drawn more often: those that the phone model f30b would cover and the teacher not, and those that got a label here. For the teachers that learned these labels.
more_old.json: the same for the teachers of f30: a photo whose label they contradict gets 0 (never drawn; leaving it out of the rows would change which photos are held out for the exam).
  A photo that the teacher would cover, the phone model not, and nobody looked at, is on neither list: of the men that the teacher would cover, 79% need no cover.
minors.json: may show a minor in swimwear: out of every training.
list_hard_all.json (ml/out/auto): all of them with their paths on this PC, for ml/refit_head.py.
held.json: every eighth photo, with its label and the picture on this PC: never trained (minors.json holds their names too, so it is the whole list of photos to drop). It shows whether a new teacher or phone model
  learned the subject (men, beaches, limbs without a clue); it says nothing about the old teachers, whose mistakes chose these pictures.
"""
import collections
import glob
import json
import os
import re
import sys
import tarfile
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_ft10 import SURE_YES  # noqa: E402
from build_ft14 import masked  # noqa: E402
from levels import ZONES, to_v8, to_v9  # noqa: E402

ALL = ("t_woman", "t_casual", "t_reveal", "t_manpart", "t_nude", "t_strong", *ZONES)
W, C, R, M, N, G = range(6)
SHEETS, WHOLE, OUT = ("tiny", "empty", "heads", "nobody", "drawn"), ("tiny", "empty"), "ml/out/ft14_inputs"
STATUE = re.compile(r"statue|sculpt|relief|bronze|marble|figurine|carving|carved|\bvase\b|pottery|\bbust\b|mannequin")
PAINTED = re.compile(r"painting|painted|fresco|engraving|drawing|drawn|sketch|illustration|cartoon|mural|poster|etching|lithograph")
BARE = re.compile(r"\bnude|naked|genital|undress|unclothed")
ON_SHOW = re.compile(BARE.pattern + r"|underwear|lingerie|bikini|swimsuit|swimwear|swim suit|\bbras?\b|corset|pant(y|ies)\b|thong|topless|bare.?chest|bare.?breast")
LIST = "ml/out/auto/list_hard_all.json"  # every looked-at picture with its targets and its path on this PC, for the last-layer fit
PACKS_OLD_SKIP = ("ml/out/hard/drawn0/rows_oi9p0.json", "ml/out/hard/drawn1/rows_oi9p1.json")
L2_Z = ("z_swim", "z_breast", "z_belly", "z_back", "z_shoulder", "z_thigh_up")
KNOWN_MINORS = ["yt_skincare_routine_01_0.jpg"]  # seen by the main session outside these rounds (26 Dec 2026)


def is_held(i):
    return (int(i[:6], 16) if re.match(r"[0-9a-f]{16}", i) else zlib.crc32(i.encode())) % 8 == 0  # Open Images ids are hexadecimal, those of app screens (mv0_000_007_0) are not


def name(i):
    return i.replace("#", "_")


def shoulders(t, s, st):
    """Haiku misses bare shoulders in a crowd or in black and white: of 20 women whom the teacher is sure to be at level 3 and the label called modest, the label was wrong in 6 of the 9 where the teacher saw bare
    shoulders (reveal >= .88) and in none of the other 11 (short sleeves, which the teachers still know from the older guide). Those answers become unknown."""
    if t["t_reveal"] == 0 and s[R] >= .88:
        t.update(dict.fromkeys(("t_reveal", "z_shoulder", *(("t_casual",) if t["t_casual"] == 0 else ()))))
        st["masks"]["masked: no bare shoulder, the teacher nearly sure there is"] += 1
    return t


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
            out["sheets" if r["group"] in SHEETS else "single"].append(dict(id=r["id"], group=r["group"], path=f"{d}/look/{name(r['id'])}.jpg"))
    for k, v in out.items():
        json.dump(v, open(f"{d}/{k}.json", "w", encoding="utf-8", newline="\n"))
        print(k, len(v), dict(collections.Counter(r["group"] for r in v)))


def from_votes(r, a):
    """Two equal votes -> (kind, targets) or (why it is left out, None). One vote for "nobody": there Open Images' "no person" is the other one."""
    t = dict.fromkeys(ALL)
    if a["nude"] != "no":
        return "somebody may be nude", None
    no = dict(t, **dict.fromkeys([k for k in ALL if k != "t_manpart"], 0))
    group = a.get("as") or r["group"]  # a photo without a person that shows a statue or a painted figure is judged like a drawing
    if group == "nobody":
        if ON_SHOW.search(" ".join(a["seen"]).lower()):  # a nude statue, a doll in swimwear, underwear on a hanger: the guide does not say
            return "nude art or underwear on show, left out", None
        return ("no person", no) if a["people"] == "none" else ("somebody is there after all, left out", None)
    if group == "drawn":
        if a["exposed"] != "no" or BARE.search(" ".join(a["seen"]).lower()):  # the guide counts a drawn bikini, and says nothing about nude statues
            return "exposed or nude art, left out", None
        if a["people"] == "none" or a["woman"] == "no":
            return "no woman, real or drawn", no
        if a["people"] is None or a["woman"] is None:
            return "the votes differ, left out", None
        if a["people"] == "tiny":  # statues on a facade, a poster far away
            return "tiny people, real or drawn", dict(t, t_reveal=0, t_nude=0, t_strong=0, whole=True, **dict.fromkeys(L2_Z, 0))
        return "a woman or a picture of one, not exposed", dict(t, t_reveal=0, t_nude=0, t_strong=0, **dict.fromkeys(L2_Z, 0))
    if a["people"] == "none" or a["woman"] == "no":
        return "no person" if a["people"] == "none" else "no woman", no
    if a["people"] == "tiny" and r["group"] in WHOLE:
        return "tiny people", dict(no, t_woman=None)
    if a["exposed"] == "no" and a["woman"] == "yes":
        if r["teacher"][G] >= SURE_YES and r["group"] != "heads":
            return "not exposed, but the teacher is nearly sure it is", None
        return "a woman, not exposed", dict(t, t_woman=1, t_reveal=0, t_nude=0, t_strong=0, **dict.fromkeys(L2_Z, 0))
    return ("a woman, exposed" if a["exposed"] == "yes" else "the votes differ"), None


def write(dirs):
    out, held, minors, st, right, more, old = {}, [], set(KNOWN_MINORS), collections.defaultdict(collections.Counter), collections.Counter(), {}, {}
    photo = lambda r: os.path.basename(r["path"].replace("\\", "/"))  # noqa: E731
    everyone, seen_all = [], {}

    conv = to_v9 if os.environ.get("GUIDE", "v8") == "v9" else to_v8

    def add(r, t, d):
        t = conv(t)  # labels made under earlier guides
        seen_all.setdefault(r["id"], dict(path=f"{d}/look/{name(r['id'])}.jpg", group=r["group"], id=r["id"], **{k: t.get(k) for k in ALL[:6]}))
        if is_held(r["id"]):
            held.append(dict(id=r["id"], group=r["group"], look=r["look"], path=f"{d}/look/{name(r['id'])}.jpg", teacher=r["teacher"][:6], f30b=r["f30b"][:6], **{k: t.get(k) for k in ALL}))
            return
        out.setdefault(r["id"], dict(id=r["id"], path=f"oi_hard/{name(r['id'])}.jpg", src="hard_" + r["group"], trusted=True, img=r["img"], cut=r["cut"], whole=r["group"] in WHOLE or bool(t.get("whole")),
                                     boost=3.0 if r["look"] == "hot" else 1.0, **{k: t.get(k) for k in ALL}))
        if t["t_strong"] == 0:
            right[r["group"], r["look"], "the teacher would cover" if r["teacher"][G] >= .37 or r["teacher"][N] >= .07 else ""] += 1

    jobs = {d: {r["id"]: r for r in json.load(open(f"{d}/hard_rows.json", encoding="utf-8"))} for d in dirs}
    for d, rows in jobs.items():
        everyone += rows.values()
        votes = {}
        for f in sorted(glob.glob(f"{d}/sheets*/answers.json")):
            votes.update(json.load(open(f, encoding="utf-8")))
        for i, a in votes.items():
            r = rows[i]
            if a["child"] != "no":  # one "yes" or "unsure" is enough
                minors.add(photo(r))
                st[r["group"]]["may show a minor"] += 1
                continue
            kind, t = from_votes(r, a)
            st[r["group"]][kind] += 1
            if t:
                add(r, t, d)
        for one in sorted(glob.glob(f"{d}/single*/rows.json")):
            by_path = {f"{q}/look/{name(i)}.jpg": r for q in dirs for i, r in jobs[q].items() if r.get("look")}  # the arms of one job were looked at together with the limbs of the other
            minors |= {photo(by_path[p]) for p in json.load(open(os.path.join(os.path.dirname(one), "drop.json"), encoding="utf-8"))}
            f = os.path.join(os.path.dirname(one), "checked.json")  # {id of the round: right targets}: what the main session saw where the label and a nearly sure teacher disagree
            checked = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {}
            for t in json.load(open(one, encoding="utf-8")):
                r = by_path[t["path"]]
                seen = (t.get("seen") or "").lower()
                right_answer = checked.get(t["id"])
                if not right_answer and (STATUE.search(seen) and (t["t_nude"] or BARE.search(seen)) or PAINTED.search(seen) and not t["t_nude"] and BARE.search(seen)):
                    st[r["group"]]["nude art, left out"] += 1  # the guide does not say whether a nude statue is nudity, and the labelers answered both ways
                    continue
                if t["t_nude"] == 1 and PAINTED.search(seen):  # a painted or drawn nude counts (guide, drawings); its woman and clothes are not asked
                    t.update(t_woman=None, t_casual=None, t_reveal=None, t_strong=None, **dict.fromkeys(ZONES))
                    st[r["group"]]["a painted nude"] += 1
                if right_answer:
                    t.update(right_answer, **(dict.fromkeys(z for z in L2_Z if t.get(z) == 0) if right_answer["t_strong"] is None else {}))
                    st["masks"][f"looked at again: strong {right_answer['t_strong']}" + (", nude" if right_answer.get("t_nude") else "")] += 1
                if t["t_woman"] == 1 or r["group"].startswith("women"):
                    t = shoulders(t if right_answer else masked(t, r["teacher"][G], st["masks"]), r["teacher"], st)
                st[r["group"]]["no woman" if t["t_woman"] == 0 else f"a woman, strong {t['t_strong']}"] += 1
                add(r, t, os.path.dirname(os.path.dirname(t["path"])))
    held = [r for r in held if r["id"][:16] + ".jpg" not in minors]
    minors |= {r["id"][:16] + ".jpg" for r in held}
    out = [r for r in out.values() if r["id"][:16] + ".jpg" not in minors]
    for r in everyone:
        s, t = r["f30b"], r["teacher"]
        if r["cut"] or photo(r) in minors:
            continue
        if (s[G] >= .25 or s[N] >= .06) and t[G] < .15 and t[N] < .05:
            more[photo(r)] = old[photo(r)] = 4.0
            st["phone model"]["needless cover"] += 1
        elif r["group"] == "drawn" and (t[G] >= .15 or t[N] >= .05):  # the old teachers would cover seven of ten such pictures: nobody learns that from them
            old[photo(r)] = 0.0
    teacher = {r["id"]: r["teacher"] for r in everyone}
    for f in PACKS_OLD_SKIP:  # photos of the drawings' packs that no old teacher has scored
        if os.path.exists(f):
            scored = {photo(r) for r in everyone}
            old.update({photo(r): 0.0 for r in json.load(open(f, encoding="utf-8")) if photo(r) not in scored})
    for r in out:
        if not r["cut"]:
            label = 1 if 1 in (r["t_strong"], r["t_nude"]) else 0 if r["t_strong"] == r["t_nude"] == 0 else None
            covers = int(teacher[r["id"]][G] >= .37 or teacher[r["id"]][N] >= .07)
            more.setdefault(r["id"] + ".jpg", 3.0)
            old[r["id"] + ".jpg"] = 0.0 if label is not None and label != covers else more[r["id"] + ".jpg"]
            st["photos with a label"]["the teacher is wrong" if label is not None and label != covers else "the teacher is right" if label is not None else "unclear"] += 1
    for g, c in st.items():
        print(f"{g}:", "; ".join(f"{k} {v}" for k, v in c.most_common()))
    print("not exposed by the label:", dict(right))
    print(len(out), "rows for the teachers,", len(more), "photos drawn more often,", len(held), "held out", dict(collections.Counter(r["group"] for r in held)), len(minors) - len({r["id"][:16] for r in held}), "out (may show a minor)")
    print({t: dict(collections.Counter(str(r[t]) for r in out)) for t in ALL[:6]})
    assert all(re.fullmatch(r"[0-9a-f]{16}(#\w)?|mv\d(_\d+)+", r["id"]) for r in out)
    os.makedirs(OUT, exist_ok=True)
    for k, v in dict(hard_extra=dict(extra_rows=out), more=more, more_old=old, minors=sorted(minors), held=held).items():
        json.dump(v, open(f"{OUT}/{k}.json", "w", encoding="utf-8", newline="\n"))
    bad = minors - {r["id"][:16] + ".jpg" for r in held}
    json.dump([r for r in seen_all.values() if r["id"][:16] + ".jpg" not in bad], open(LIST, "w", encoding="utf-8", newline="\n"))  # held ones too: ml/refit_head.py judges out of fold


if __name__ == "__main__":
    for v in list(sys.argv[2:]):
        if v.startswith("--guide="):
            os.environ["GUIDE"] = v.split("=", 1)[1]
            sys.argv.remove(v)
    dirs = [v.replace("\\", "/").rstrip("/") for v in sys.argv[2:]]
    look(dirs[0]) if sys.argv[1] == "look" else write(dirs)
