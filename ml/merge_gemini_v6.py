"""Check and merge the guide-v6 labels of ml/out/gemini_v6 (built by ml/build_gemini_v6.py, labeled by Gemini subagents).

    ml/.venv/Scripts/python ml/merge_gemini_v6.py            # progress + checks only
    ml/.venv/Scripts/python ml/merge_gemini_v6.py --write    # + ml/out/gemini_v6/{teacher_rows,leggings_test,drop}.json

- Parts B, C, D (training regions): hard labels for teacher ft10 (levels.targets + zone_targets), one vote.
- Part A (locked v5 regions): only `leggings_no_skirt`, for locked v6. The user keeps the one Sonnet vote for the rest.
- May show a minor (`minor` yes / `skip`, or `unclear` with exposed skin): the path goes to drop.json and never trains.
A part counts only when it is complete and well formed; files named *.bad.jsonl are ignored.
"""
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levels import L2_ZONES, L3_ZONES, NO_LEVEL_ZONES, ZONES, targets, zone_targets  # noqa: E402

D = "ml/out/gemini_v6"
FIELDS = ("nudity implied_nudity swimwear_or_underwear breast_skin belly_skin back_skin shoulder_skin upper_thigh_skin "
          "chest_below_collarbone upper_arm_skin knee_or_thigh leggings_no_skirt man_visible man_partial man_nude drawn skip "
          "unreadable cut_off").split()
EXPOSED = ("nudity", "implied_nudity", "man_nude", "man_partial") + L2_ZONES
ASKED = L2_ZONES + L3_ZONES + NO_LEVEL_ZONES  # every skin or clothing question about women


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


def load_part(name):
    want = [line.split("\t")[0] for line in open(f"{D}/batch_{name}.txt", encoding="utf-8") if line.strip()]
    path, rows, errs = f"{D}/labels_{name}.jsonl", {}, []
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
    return want, rows, errs


def maybe_minor(r):
    return r.get("skip") or r.get("minor") == "yes" or (r.get("minor") == "unclear" and any(r.get(k) for k in EXPOSED))


def main():
    m = json.load(open(f"{D}/map.json", encoding="utf-8"))
    names = sorted(os.path.basename(p)[6:-4] for p in glob.glob(f"{D}/batch_*.txt"))
    train, test, drop, stat = [], [], [], collections.Counter()
    done = []
    for name in names:
        want, rows, errs = load_part(name)
        full = len(rows) == len(want)
        if rows or errs:
            c = collections.Counter(k for r in rows.values() for k in ("unreadable", "skip", "leggings_no_skirt") if r.get(k))
            print(f"{name}: {len(rows)}/{len(want)}{' DONE' if full else ''} {dict(c)}" + (f" ERRORS {len(errs)} {errs[:3]}" if errs else ""))
        stat["rows"] += len(rows)
        stat["errors"] += len(errs)
        if not full:
            continue
        done.append(name)
        for i, r in rows.items():
            src = m[i]["src"]
            if maybe_minor(r):
                drop.append(src)
            elif r["unreadable"]:
                stat["unreadable"] += 1
            elif name[0] == "A":
                test.append(dict(path=src, sha1=m[i]["sha1"], part=m[i]["part"], leggings_no_skirt=r["leggings_no_skirt"]))
            else:
                z = zone_targets(r if not r["drawn"] else {**r, **{k: False for k in ASKED
                                                                    if k not in ("swimwear_or_underwear", "breast_skin")}})
                assert set(z) == set(ZONES)
                train.append(dict(path=src, src="gemini_v6", trusted=True, leggings=r["leggings_no_skirt"], **targets(r), **z))
    print(f"total {stat['rows']} of {len(m)}; complete parts {len(done)} of {len(names)}; errors {stat['errors']}")
    print("complete parts ->", len(train), "teacher rows,", len(test), "test rows,", len(drop), "dropped (maybe a minor),",
          stat["unreadable"], "unreadable; positives:",
          {t: sum(r[t] == 1 for r in train) for t in ("t_woman", "t_casual", "t_reveal", "t_strong", "t_nude", "t_manpart")},
          "leggings", sum(r["leggings"] for r in train))
    if "--write" in sys.argv:
        for f, v in (("teacher_rows", train), ("leggings_test", test), ("drop", drop)):
            json.dump(v, open(f"{D}/{f}.json", "w", encoding="utf-8", newline="\n"))
        print("written")


if __name__ == "__main__":
    main()
