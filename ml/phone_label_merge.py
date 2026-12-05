"""Merge two independent agent votes on the phone label set (docs/labeling-guide.md section 6).

    ml/.venv/Scripts/python ml/phone_label_merge.py apps/android-spike/tools/build/label_set

Reads <set>/v4/voteA_*.jsonl and voteB_*.jsonl. Prints agreement per field on regions where at least one
vote said true (overall agreement is inflated by all-false regions), writes <set>/v4/disputes.jsonl (one
row per region with the disputed fields and both answers) and, once <set>/v4/opus.jsonl exists (rows
{id, <field>: value, ...} deciding the disputed fields), writes <set>/labels_v4.jsonl.
"""
import glob
import json
import os
import sys
from collections import Counter

# Fields that change a level, a target or the evaluation slices.
DECIDING = ("woman_visible", "nudity", "swimwear_or_underwear", "breast_skin", "belly_skin", "back_skin",
            "shoulder_skin", "upper_thigh_skin", "chest_below_collarbone", "upper_arm_skin", "knee_or_thigh",
            "man_visible", "man_partial", "man_nude", "minor", "skip", "unreadable", "cut_off")


def load(pattern):
    out = {}
    for p in sorted(glob.glob(pattern)):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                out[r["id"]] = r
    return out


def norm(v):
    return v if isinstance(v, str) else bool(v)


def main():
    D = sys.argv[1]
    A, B = load(f"{D}/v4/voteA_*.jsonl"), load(f"{D}/v4/voteB_*.jsonl")
    ids = sorted(set(A) & set(B))
    print(f"votes: A {len(A)} B {len(B)} both {len(ids)}")
    pos, dis = Counter(), Counter()
    disputes = []
    for i in ids:
        d = {}
        for f in DECIDING:
            a, b = norm(A[i].get(f)), norm(B[i].get(f))
            if isinstance(a, bool):
                if a or b:
                    pos[f] += 1
                    dis[f] += a != b
            if a != b:
                d[f] = [A[i].get(f), B[i].get(f)]
        if d:
            disputes.append(dict(id=i, disputed=d, note_a=A[i].get("note"), note_b=B[i].get("note")))
    print("agreement on regions where a vote said true (field: agree/total):")
    for f in DECIDING:
        if pos[f]:
            print(f"  {f:24s} {pos[f] - dis[f]:3d}/{pos[f]:3d}  ({1 - dis[f] / pos[f]:.0%})")
    print(f"regions with any dispute: {len(disputes)} / {len(ids)}")
    with open(f"{D}/v4/disputes.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in disputes:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    op = f"{D}/v4/opus.jsonl"
    if not os.path.exists(op):
        print("no opus.jsonl yet: labels_v4.jsonl not written")
        return
    O = load(op)
    missing = [r["id"] for r in disputes if r["id"] not in O]
    assert not missing, f"opus decisions missing for {len(missing)} regions, e.g. {missing[:3]}"
    with open(f"{D}/labels_v4.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for i in ids:
            r = dict(A[i])
            for f in DECIDING:
                if norm(A[i].get(f)) != norm(B[i].get(f)):
                    r[f] = O[i][f]
            r["source"] = "haiku2+opus" if i in O else "haiku2"
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote labels_v4.jsonl: {len(ids)} regions, {len(O)} decided by Opus")


if __name__ == "__main__":
    main()
