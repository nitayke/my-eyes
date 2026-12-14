"""Merge Gemini labels (via Antigravity) on phone label-set regions into the label sets.

One vote is the default since 11 Dec 2026 (user): if only labels_copilot.jsonl, labels_pro.jsonl or labels_flash.jsonl exists, its rows are
taken as they are (source "gemini1"). Since 13 Dec 2026 the batch is labeled in three parts by Antigravity agents
(TASK.md there): labels_part1..3.jsonl are joined and taken as one vote (source "agent1"); rows whose note is
"could not open" are left out (unlabeled, not negatives). If both exist (older two-vote batches), only rows where they agree are kept.

Used after the 10 Dec 2026 loss of tools/build: the recovered labels (labels_v4_recovered.jsonl, kept as is)
plus the regions relabeled by Gemini (ml/out/gemini_relabel_phone/TASK.md). A Gemini region is kept only
when both models agree on every deciding field; the rest are listed as disputes and left out.

    ml/.venv/Scripts/python ml/phone_label_merge_gemini.py [ml/out/gemini_relabel_phone]

Writes <set>/labels_v4.jsonl = recovered rows + agreed Gemini rows (source "gemini2"), for every set named
in batch.txt (column 3), and <dir>/disputes.jsonl.
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phone_label_merge import DECIDING, norm  # noqa: E402

BUILD = "apps/android-spike/tools/build"
FIELDS = DECIDING + ("implied_nudity", "drawn")


def load(p):
    out = {}
    for l in open(p, encoding="utf-8"):
        l = l.strip()
        if l:
            try:
                r = json.loads(l)
                out[r["id"]] = r
            except (ValueError, KeyError):
                print("bad line in", p, ":", l[:80])
    return out


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "ml/out/gemini_relabel_phone"
    sets = {}
    for l in open(f"{d}/batch.txt", encoding="utf-8"):
        if l.strip():
            i, _, s = l.rstrip("\n").split("\t")
            sets[i] = s
    A, B = (load(f"{d}/labels_{m}.jsonl") if os.path.exists(f"{d}/labels_{m}.jsonl") else None for m in ("flash", "pro"))
    parts = [f"{d}/labels_part{k}.jsonl" for k in (1, 2, 3) if os.path.exists(f"{d}/labels_part{k}.jsonl")]
    if parts:  # one vote, three agents on disjoint id ranges (13 Dec 2026)
        P = {}
        for p in parts:
            P.update(load(p))
        agreed = {i: dict(r, source="agent1") for i, r in P.items()
                  if i in sets and r.get("note") != "could not open"}
        print(f"batch {len(sets)} | one vote (agents, {len(parts)} parts): {len(P)} rows, {len(agreed)} kept")
        return write(d, sets, agreed)
    C = load(f"{d}/labels_copilot.jsonl") if os.path.exists(f"{d}/labels_copilot.jsonl") else None
    if C is not None and A is None and B is None:  # one vote by the Copilot agent (any agent may label, 12 Dec 2026)
        agreed = {i: dict(r, source="copilot1") for i, r in C.items() if i in sets}
        print(f"batch {len(sets)} | one vote (copilot): {len(agreed)} rows")
        return write(d, sets, agreed)
    if A is None and B is None:
        sys.exit(f"no labels_flash/pro/copilot.jsonl in {d}")
    if A is None or B is None:  # one vote (the default since 11 Dec 2026)
        one = A if B is None else B
        agreed = {i: dict(r, source="gemini1") for i, r in one.items() if i in sets}
        print(f"batch {len(sets)} | one vote ({'flash' if B is None else 'pro'}): {len(agreed)} rows")
        return write(d, sets, agreed)
    print(f"batch {len(sets)} | flash {len(A)} | pro {len(B)} | both {len(set(A) & set(B) & set(sets))}")
    agreed, disputes, why = {}, [], Counter()
    for i in sorted(set(A) & set(B) & set(sets)):
        diff = {f: [A[i].get(f), B[i].get(f)] for f in FIELDS if norm(A[i].get(f)) != norm(B[i].get(f))}
        if diff:
            disputes.append(dict(id=i, disputed=diff))
            why.update(diff)
        else:
            agreed[i] = dict(A[i], source="gemini2")
    print(f"agreed {len(agreed)} | disputed {len(disputes)} | fields: {dict(why.most_common(8))}")
    with open(f"{d}/disputes.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in disputes:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    write(d, sets, agreed)


def write(d, sets, agreed):
    for s in sorted(set(sets.values())):
        base = load(f"{BUILD}/{s}/labels_v4_recovered.jsonl")
        add = {i: r for i, r in agreed.items() if sets[i] == s and i not in base}
        with open(f"{BUILD}/{s}/labels_v4.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for r in list(base.values()) + list(add.values()):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{s}: {len(base)} recovered + {len(add)} Gemini = {len(base) + len(add)} regions")


if __name__ == "__main__":
    main()
