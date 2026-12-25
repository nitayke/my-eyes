"""Older training labels that are wrong, for the next teachers: ml/out/ft14_inputs/fix_old.json = {path: {target: value, or null for unknown}}, applied by ml/kaggle_ft14/run.py to the rows of the older sets.

Commons photos were called nude by their category (25 Dec 2026: the tree under "nude men" holds barefoot hikers, judo, lifeguards, soldiers, boats), and each such photo went into phone screens too
(ext_nude_synth). The students before f30 learned these labels. The teachers leave both sets out (TEACHER_EXCLUDE), so only 18 of the corrected rows are theirs. Three judges look at each photo: the
teachers (ft8 and ft10, which never learned most of these labels), the phone model, and a fit on its features that never saw the photo's series (nude_doubts.json; RESULTS.md, 25 Dec). A word of nudity
in the file's name beats them.
  all of them under .1            not nude; a man without a woman near him: nothing to cover at any level
  one of the first two under .5   unknown

    ml/.venv/Scripts/python ml/build_fix.py        # then copy fix_old.json to ml/out/f31_inputs
"""
import collections
import json
import re

IN = "ml/out/ft14_inputs"
W, C, R, M, N, G = range(6)
WORD = re.compile(r"nud|naked|nackt|penis|genital|scrot|testic|erect|topless|breast|vulva|vagin|nipple|desnud|buttock|unclothed|undress", re.I)


def main():
    doubts = {r["path"].replace("\\", "/"): r for r in json.load(open(f"{IN}/nude_doubts.json", encoding="utf-8"))}
    teach = json.load(open(f"{IN}/old_teach.json", encoding="utf-8"))  # mean of ft8 and ft10 for all older rows
    fix, st = {}, collections.Counter()
    for p, r in doubts.items():
        who, s, name = "men" if "/nude_men/" in p else "women", teach.get(p), p.split("/")[-1]
        if s is None:
            continue
        low, word = min(r["teach"], r["oof"]) < .5, WORD.search(name)
        if low and word and "beach" not in name.lower():  # people on a "nude beach" are often too small to tell
            st[who, "right by its name"] += 1
        elif max(r["teach"], r["oof"], r["phone"]) < .1 and not word:
            fix[p] = dict(t_nude=0)
            if who == "men" and s[W] < .15 and s[G] < .15:
                fix[p].update(t_woman=0, t_casual=0, t_reveal=0, t_strong=0)
            st[who, "not nude"] += 1
        elif low:
            fix[p] = dict(t_nude=None)
            st[who, "unknown"] += 1
        else:
            st[who, "right"] += 1
    n = collections.Counter()
    for line in open("ml/data/ext_nude_synth/labels.jsonl", encoding="utf-8"):
        r = json.loads(line)
        f = fix.get(r["src_path"].replace("\\", "/"))
        if f and r.get("t_nude") == 1:
            fix[r["path"].replace("\\", "/")] = dict(f)
            n["not nude" if f["t_nude"] == 0 else "unknown"] += 1
    json.dump(fix, open(f"{IN}/fix_old.json", "w", encoding="utf-8", newline="\n"))
    print("photos:", {" ".join(k): v for k, v in sorted(st.items())}, "| phone screens made of them:", dict(n), "|", len(fix), "rows")


if __name__ == "__main__":
    main()
