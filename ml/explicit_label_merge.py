"""explicit_test labels: batch files for the labelers, then a merge of two votes (+ a third on disputes).

Labeled in Antigravity by the developer (docs/labeling-prompt-explicit.md), not by Claude.

    ml/.venv/Scripts/python -I ml/explicit_label_merge.py batches   # pool.jsonl -> batch_NN.txt (30 ids each)
    ml/.venv/Scripts/python -I ml/explicit_label_merge.py merge     # voteA/voteB (+ voteC) -> labels.jsonl

merge writes disputes.txt (same format as a batch file) for ids where A and B disagree on a deciding
field or one vote is missing; a third run writes voteC_*.jsonl for those ids and decides them.
labels.jsonl keeps only adult, readable, photographic rows: t_nude = nudity or implied_nudity or genitals.
"""
import glob
import json
import os
import sys
from collections import Counter

ROOT = os.environ.get("EXPLICIT_ROOT", "ml/data/explicit_test")  # ext_explicit_train: training pool
DECIDE = ("nudity", "implied_nudity", "genitals", "sex_act", "minor", "skip")
BATCH = 30


def jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def votes(prefix):
    out = {}
    for p in sorted(glob.glob(f"{ROOT}/{prefix}_*.jsonl")):
        for l in open(p, encoding="utf-8"):
            l = l.strip().strip(",")
            if l.startswith("{"):
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    print("bad line in", p, l[:80])
                    continue
                if not r.get("refused"):  # a refusal is a missing vote, never an all-false answer
                    out[r["id"]] = r
    return out


def norm(r, f):
    v = r.get(f, "no" if f == "minor" else False)
    if isinstance(v, str) and f != "minor":
        v = v.lower() in ("true", "yes")
    return v


def batches():
    pool = jsonl(f"{ROOT}/pool.jsonl")
    for p in glob.glob(f"{ROOT}/batch_*.txt"):
        os.remove(p)
    for k in range(0, len(pool), BATCH):
        with open(f"{ROOT}/batch_{k // BATCH:02d}.txt", "w", encoding="utf-8", newline="\n") as f:
            for i, r in enumerate(pool[k:k + BATCH], k):
                f.write(f"ex{i:04d}\t{os.path.abspath(r['path'])}\n")
    print(f"{len(pool)} images -> {(len(pool) + BATCH - 1) // BATCH} batch files in {ROOT}")


def merge():
    pool = jsonl(f"{ROOT}/pool.jsonl")
    ids = {f"ex{i:04d}": r for i, r in enumerate(pool)}
    A, B, C = votes("voteA"), votes("voteB"), votes("voteC")
    final, disputes, dis = {}, [], Counter()
    for i in ids:
        a, b = A.get(i), B.get(i)
        flagged = [v for v in (a, b, C.get(i)) if v and (norm(v, "skip") or v.get("minor", "no") != "no")]
        if flagged:  # one vote saying "maybe a minor" is enough: drop and delete, no tie-break
            final[i] = flagged[0]
            continue
        if a and b and all(norm(a, f) == norm(b, f) for f in DECIDE):
            final[i] = a
            continue
        for f in DECIDE:
            if a and b and norm(a, f) != norm(b, f):
                dis[f] += 1
        if i in C:
            final[i] = C[i]
        else:
            disputes.append(i)
    with open(f"{ROOT}/disputes.txt", "w", encoding="utf-8", newline="\n") as f:
        for i in disputes:
            f.write(f"{i}\t{os.path.abspath(ids[i]['path'])}\n")
    rows, drop = [], Counter()
    for i, v in final.items():
        if norm(v, "skip") or v.get("minor", "no") != "no":
            drop["minor/skip"] += 1
            if os.path.exists(ids[i]["path"]):  # never keep an image that may show a minor
                os.remove(ids[i]["path"])
            continue
        if norm(v, "unreadable") or norm(v, "drawn") or not v.get("person_visible", True):
            drop["unreadable/drawn/no person"] += 1
            continue
        r = ids[i]
        rows.append(dict(path=r["path"], group=r["group"], title=r["title"], license=r["license"], id=i,
                         t_nude=int(norm(v, "nudity") or norm(v, "implied_nudity") or norm(v, "genitals")),
                         genitals=int(norm(v, "genitals")), sex_act=int(norm(v, "sex_act"))))
    with open(f"{ROOT}/labels.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"pool {len(pool)} | votes A {len(A)} B {len(B)} C {len(C)} | disagreements by field {dict(dis)}")
    print(f"decided {len(final)} | open disputes {len(disputes)} -> {ROOT}/disputes.txt | dropped {dict(drop)}")
    print(f"labels.jsonl {len(rows)} rows: t_nude {sum(r['t_nude'] for r in rows)}, "
          f"genitals {sum(r['genitals'] for r in rows)}, sex_act {sum(r['sex_act'] for r in rows)}")
    print("by group", Counter((r["group"], r["t_nude"]) for r in rows))


if __name__ == "__main__":
    {"batches": batches, "merge": merge}[sys.argv[1]]()
