"""Guide v5 delta on the phone label set: two independent agent votes on the three fields v5 changed
(docs/labeling-prompt-v5-delta.md), merged on top of labels_v4.jsonl.

    ml/.venv/Scripts/python ml/phone_label_merge_v5.py apps/android-spike/tools/build/label_set

Reads <set>/v5/voteA_*.jsonl and voteB_*.jsonl; writes <set>/v5/disputes.jsonl (fields the votes disagree
on, with both answers and the v4 answer as context) and, once <set>/v5/opus.jsonl decides them,
<set>/labels_v5.jsonl = v4 rows + woman_visible / implied_nudity / drawn (+ skip). Prints what changed.
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phone_label_merge import load, norm  # noqa: E402

FIELDS = ("woman_visible", "implied_nudity", "drawn", "skip")


def main():
    D = sys.argv[1]
    V4 = load(f"{D}/labels_v4.jsonl")
    A, B = load(f"{D}/v5/voteA_*.jsonl"), load(f"{D}/v5/voteB_*.jsonl")
    ids = sorted(V4)
    miss = [i for i in ids if i not in A or i not in B]
    print(f"v4 {len(V4)} | votes A {len(A)} B {len(B)} | missing a vote: {len(miss)} {miss[:5]}")
    pos, dis, disputes = Counter(), Counter(), []
    for i in ids:
        if i in miss:  # Opus answers these from scratch (all fields)
            disputes.append(dict(id=i, disputed={f: ["?", "?"] for f in FIELDS}, v4_woman_visible=V4[i].get("woman_visible"),
                                 note_a=None, note_b=None))
            continue
        d = {}
        for f in FIELDS:
            a, b = norm(A[i].get(f, False if f != "woman_visible" else None)), norm(B[i].get(f, False if f != "woman_visible" else None))
            if f == "woman_visible" or a or b:
                pos[f] += 1
                dis[f] += a != b
            if a != b:
                d[f] = [A[i].get(f), B[i].get(f)]
        if d:
            disputes.append(dict(id=i, disputed=d, v4_woman_visible=V4[i].get("woman_visible"),
                                 note_a=A[i].get("note"), note_b=B[i].get("note")))
    for f in FIELDS:
        if pos[f]:
            print(f"  {f:16s} agree {pos[f] - dis[f]:3d}/{pos[f]:3d}")
    print(f"regions with any dispute: {len(disputes)}")
    os.makedirs(f"{D}/v5", exist_ok=True)
    with open(f"{D}/v5/disputes.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in disputes)
    op = f"{D}/v5/opus.jsonl"
    if not os.path.exists(op):
        print("no v5/opus.jsonl yet: labels_v5.jsonl not written")
        return
    O = load(op)
    left = [r["id"] for r in disputes if r["id"] not in O] + [i for i in miss if i not in O]
    assert not left, f"opus decisions missing for {len(left)} regions, e.g. {left[:3]}"
    changes = Counter()
    with open(f"{D}/labels_v5.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for i in ids:
            r = dict(V4[i])
            if True:  # a region missing a vote (id typo in the vote file) is decided by Opus alone
                for f in FIELDS:
                    if i in miss:
                        a = b = O[i].get(f, False if f != "woman_visible" else None)
                    else:
                        a, b = A[i].get(f), B[i].get(f)
                    v = O[i].get(f, a) if norm(a) != norm(b) else a
                    if f == "woman_visible" and v is None:
                        continue
                    if f == "woman_visible" and v != r.get(f):
                        changes[f"woman {r.get(f)} -> {v}"] += 1
                    elif f != "woman_visible" and v:
                        changes[f] += 1
                    r[f] = v if f == "woman_visible" else bool(v)
                r["source_v5"] = "haiku2+opus" if i in O else "haiku2"
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote labels_v5.jsonl ({len(ids)} regions, {len(O)} with Opus decisions); changes vs v4:", dict(changes))


if __name__ == "__main__":
    main()
