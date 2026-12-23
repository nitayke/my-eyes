"""Check and merge the guide-v6 labels of ml/out/gemini_v6 (built by ml/build_gemini_v6.py, labeled by Gemini subagents
and, since 24 Dec 2026, by Haiku subagents in its haiku/ folder).

    ml/.venv/Scripts/python ml/merge_gemini_v6.py            # progress + checks only
    ml/.venv/Scripts/python ml/merge_gemini_v6.py --write    # + ml/out/gemini_v6/{teacher_rows,leggings_test,drop}.json
    ... --partial                                            # also the good lines of parts that are not finished yet

- Parts B, C, D (training regions): hard labels for teacher ft10 (levels.targets + zone_targets), one vote.
- Part A (locked v5 regions): only `leggings_no_skirt`, for locked v6. The user keeps the one Sonnet vote for the rest.
- May show a minor (`minor` yes / `skip`, or `unclear` with exposed skin): the path goes to drop.json and never trains.
A part counts only when every id of it is answered; a malformed line is left out alone. Files named *.bad*.jsonl are ignored.
- Filler: on 24 Dec four Gemini parts were lines written without looking ("phone screen crop showing web content", 145 of
  150). A part where one description repeats more than MAX_REPEAT times never counts.
- Haiku parts (haiku/batch_H*.txt) hide 4 images with a known answer each (ids a....): they are scored here, never trained.
  An image that both labeled keeps the Gemini answer.
- `unreadable` images whose description has no trace of a person (black video frames, strips of UI, slivers of a photo) train as "nothing exposed":
  the app must never cover what it cannot recognize (user, 16 Dec 2026). Whether a person is there stays unknown. Other unreadable images are left out.
"""
import collections
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levels import L2_ZONES, L3_ZONES, NO_LEVEL_ZONES, ZONES, targets, zone_targets  # noqa: E402

D = "ml/out/gemini_v6"
FIELDS = ("nudity implied_nudity swimwear_or_underwear breast_skin belly_skin back_skin shoulder_skin upper_thigh_skin "
          "chest_below_collarbone upper_arm_skin knee_or_thigh leggings_no_skirt man_visible man_partial man_nude drawn skip "
          "unreadable cut_off").split()
EXPOSED = ("nudity", "implied_nudity", "man_nude", "man_partial") + L2_ZONES
ASKED = L2_ZONES + L3_ZONES + NO_LEVEL_ZONES  # every skin or clothing question about women
MAX_REPEAT = 4  # real descriptions repeat at most twice in 150 images
NOT_THERE = r"\b(no|not|nobody|without|cannot|can't|unclear|unidentifiable|nothing)\b[^.;,]*"
A_PERSON = (r"skin|flesh|\blegs?\b|\barms?\b|limb|torso|\bbod(y|ies)\b|\bbare\b|chest|\bback\b|shoulder|thigh|belly|breast|\bwom[ae]n\b|\bm[ae]n\b|girl"
            r"|\bboy|person|people|figure|hand|finger|\bface|hair|swim|bikini|dress|garment|cloth|lingerie|wrestl|athlet|danc|foot|feet|nude|tattoo"
            r"|crowd|\blip|portrait|character|celebrit|carpet")


def bad(r):
    """Why a line is malformed, or None."""
    if r.get("skip"):
        return None if r.get("id") else "no id"
    miss = [k for k in FIELDS if not isinstance(r.get(k), bool)]
    if miss:
        return f"missing or not boolean: {miss[:3]}"
    if r.get("woman_visible") not in ("none", "face_only", "yes") or r.get("minor") not in ("no", "unclear", "yes"):
        return "bad woman_visible / minor"
    if not r["unreadable"] and len(str(r.get("seen", "")).split()) < 2:
        return "empty seen"
    if r["woman_visible"] == "none" and not r["drawn"] and any(r[z] for z in ASKED):
        return "skin or clothing answers without a woman"
    return None


def load_part(name, folder=D):
    want = [line.split("\t")[0] for line in open(f"{folder}/batch_{name}.txt", encoding="utf-8") if line.strip()]
    path, rows, errs = f"{folder}/labels_{name}.jsonl", {}, []
    for n, line in enumerate(open(path, encoding="utf-8") if os.path.exists(path) else [], 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            errs.append((n, "not JSON"))
            continue
        why = bad(r) or ("foreign id" if r["id"] not in want else "duplicate id" if r["id"] in rows else None)
        if why:
            errs.append((r.get("id", n), why))
        else:
            rows[r["id"]] = r
    seen = collections.Counter(str(r.get("seen", "")).strip().lower() for r in rows.values() if not r.get("skip")).most_common(1)
    if seen and seen[0][1] > MAX_REPEAT:
        errs.append((name, f"FILLER: {seen[0][1]} rows say '{seen[0][0][:50]}', the whole part is refused"))
        rows = {}
    return want, rows, errs


def empty_picture(r):
    """An unreadable image whose description mentions no person, except to say there is none to see."""
    return not re.search(A_PERSON, re.sub(NOT_THERE, "", str(r.get("seen", "")).lower()))


def maybe_minor(r):
    return r.get("skip") or r.get("minor") == "yes" or (r.get("minor") == "unclear" and any(r.get(k) for k in EXPOSED))


def main():
    m = json.load(open(f"{D}/map.json", encoding="utf-8"))
    H = f"{D}/haiku"
    names = sorted(os.path.basename(p)[6:-4] for p in glob.glob(f"{D}/batch_*.txt"))
    haiku = sorted(os.path.basename(p)[6:-4] for p in glob.glob(f"{H}/batch_H*.txt"))
    train, test, drop, stat = [], [], [], collections.Counter()
    done, by_gemini, known = [], set(), load_part("A01")[1]
    for name in names + haiku:
        want, rows, errs = load_part(name, H if name in haiku else D)
        full = bool(rows) and set(rows) | {e[0] for e in errs} >= set(want)
        if rows or errs:
            c = collections.Counter(k for r in rows.values() for k in ("unreadable", "skip", "leggings_no_skirt") if r.get(k))
            print(f"{name}: {len(rows)}/{len(want)}{' DONE' if full else ''} {dict(c)}"
                  + (f" ERRORS {len(errs)} {errs[:3]}" if errs else ""))
        stat["rows"] += len(rows)
        stat["errors"] += len(errs)
        if not full and not ("--partial" in sys.argv and rows):
            continue
        done += [name] if full else []
        if name not in haiku:
            by_gemini |= set(rows)
        for i, r in rows.items():
            if name in haiku and (i[0] == "a" or i in by_gemini):
                if i[0] == "a" and not (maybe_minor(r) or r["unreadable"]):
                    truth = targets(known[i])["t_strong"]
                    stat[f"control {truth:.0f} ok"] += targets(r)["t_strong"] == truth
                    stat[f"control {truth:.0f}"] += 1
                continue
            src = m[i]["src"]
            if maybe_minor(r):
                drop.append(src)
            elif r["unreadable"]:
                stat["unreadable"] += 1
                if name[0] != "A" and empty_picture(r):
                    stat["empty pictures used"] += 1
                    train.append(dict(path=src, src="haiku_v6" if name in haiku else "gemini_v6", trusted=True, leggings=False, t_woman=None,
                                      t_casual=0, t_reveal=0, t_manpart=None, t_nude=0, t_strong=0,
                                      **dict.fromkeys(ZONES, 0)))
            elif name[0] == "A":
                test.append(dict(path=src, sha1=m[i]["sha1"], part=m[i]["part"], leggings_no_skirt=r["leggings_no_skirt"]))
            else:
                z = zone_targets(r if not r["drawn"] else {**r, **{k: False for k in ASKED
                                                                    if k not in ("swimwear_or_underwear", "breast_skin")}})
                assert set(z) == set(ZONES)
                train.append(dict(path=src, src="haiku_v6" if name in haiku else "gemini_v6", trusted=True, leggings=r["leggings_no_skirt"], **targets(r), **z))
    print(f"total {stat['rows']} of {len(m)}; complete parts {len(done)} of {len(names) + len(haiku)}; errors {stat['errors']}")
    if haiku:
        print(f"Haiku: {sum(r['src'] == 'haiku_v6' for r in train)} teacher rows; hidden controls: exposed found "
              f"{stat['control 1 ok']} of {stat['control 1']}, not exposed kept {stat['control 0 ok']} of {stat['control 0']}")
    print("complete parts ->", len(train), "teacher rows,", len(test), "test rows,", len(drop), "dropped (maybe a minor),",
          stat["unreadable"], f"unreadable ({stat['empty pictures used']} of them empty pictures, used as not exposed); positives:",
          {t: sum(r[t] == 1 for r in train) for t in ("t_woman", "t_casual", "t_reveal", "t_strong", "t_nude", "t_manpart")},
          "leggings", sum(r["leggings"] for r in train))
    if "--write" in sys.argv:
        for f, v in (("teacher_rows", train), ("leggings_test", test), ("drop", drop)):
            json.dump(v, open(f"{D}/{f}.json", "w", encoding="utf-8", newline="\n"))
        print("written")


if __name__ == "__main__":
    main()
