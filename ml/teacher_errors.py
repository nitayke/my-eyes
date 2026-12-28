"""Is the 12% of the teachers (modest women covered at 88% of level 3 found) their own error, a wrong label of the test, or a picture nobody can decide? (28 Dec 2026, before f36.)

    ml/.venv/Scripts/python ml/teacher_errors.py list     # -> ml/out/f36/teach/list.json, for: ml/label_round.py make ml/out/f36/teach/r1 ml/out/f36/teach/list.json --test --size 40
    ml/.venv/Scripts/python ml/teacher_errors.py report   # needs phone_errors.py's answers of the teachers

The labelers are blind: the groups are only in map.json. The "agreed" groups (label and teachers say the same) measure how often the labeler himself is wrong.
"""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phone_errors import C, D, R, TEACH, sig, women  # noqa: E402

OUT, FOUND = "ml/out/f36/teach", .88


def load():
    rows = [json.loads(v) for v in open("ml/locked_test_v12.jsonl", encoding="utf-8")]
    at, z = women(rows), {}
    for n, w in TEACH:
        for e in ("", "_rest"):
            d = np.load(f"{D}/teacher_{n}{e}.npz")
            for i, v in zip(d["at"], d["z"]):
                z[i] = z.get(i, 0) + w * v
    t = sig(np.array([z[i] for i in at]))[:, [C, R]].max(1)
    return rows, at, t, np.array([rows[i]["cat"] != "modest_woman" for i in at])


def make():
    rows, at, t, y = load()
    bar = np.quantile(t[y], 1 - FOUND)
    rng, out = np.random.default_rng(36), []
    group = np.where(y, np.where(t < bar, "missed", "agreed_yes"), np.where(t >= bar, "covered", "agreed_no"))
    for g in ("covered", "missed", "agreed_yes", "agreed_no"):
        k = np.flatnonzero(group == g)
        k = k if not g.startswith("agreed") else rng.choice(k, 28, replace=False)
        out += [dict(path=rows[at[i]]["path"], group=g, row=int(at[i]), teacher=round(float(t[i]), 3)) for i in k]
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/list.json", "w", encoding="utf-8", newline="\n"))
    print(f"bar {bar:.3f};", dict(collections.Counter(r["group"] for r in out)))


def report():
    votes = {r["path"]: r for r in json.load(open(f"{OUT}/r1/test_votes.json", encoding="utf-8"))}
    lst, out = json.load(open(f"{OUT}/list.json", encoding="utf-8")), []
    for r in lst:
        v = votes.get(r["path"])
        out.append(dict(r, vote=None if v is None else int(v["t_casual"] == 1 or v["t_reveal"] == 1), zones=[k for k in v or {} if k.startswith("z_") and v[k] == 1], seen=(v or {}).get("seen")))
    for g, right in (("agreed_yes", 1), ("agreed_no", 0), ("covered", 0), ("missed", 1)):
        q = [r for r in out if r["group"] == g]
        print(f"{g:10s} {len(q):3d}: like the test's label {sum(r['vote'] == right for r in q)}, the opposite {sum(r['vote'] == 1 - right for r in q)}, no answer {sum(r['vote'] is None for r in q)}")
    for g, right in (("covered", 0), ("missed", 1)):
        q = [r for r in out if r["group"] == g and r["vote"] == 1 - right]
        print(g, "against the label, by the teachers' answer:", sorted(r["teacher"] for r in q))
        print("   zones:", collections.Counter(z for r in q for z in r["zones"]).most_common())
    json.dump(out, open(f"{OUT}/votes.json", "w", encoding="utf-8", newline="\n"), ensure_ascii=False)


def again():
    """The same table with the labels that the main session decided on contact sheets (mine_answers.json: main = 1 / 0 / None)."""
    import torch
    import train_student as ts
    rows, at, t, y = load()
    h, pos = np.load("ml/out/f34/feats_f34m/locked.npz")["h"], {a: i for i, a in enumerate(at)}
    with torch.inference_mode():
        s = torch.sigmoid(ts.load_net("ml/out/f34/f34m.pt").eval().head(torch.tensor(h[at].astype("float32")))[:, :6].double()).numpy()[:, [C, R]].max(1)
    fixed, sure = y.copy(), np.ones(len(y), bool)
    for r in json.load(open(f"{OUT}/mine_answers.json", encoding="utf-8")):
        if not r["group"].startswith("agreed"):
            i = pos[r["row"]]
            sure[i] = r["main"] is not None
            fixed[i] = bool(r["main"]) if sure[i] else y[i]
    rng, at_found = np.random.default_rng(0), lambda v, q, k: np.mean(v[k][~q[k]] >= np.quantile(v[k][q[k]], 1 - FOUND))
    for name, q, m in (("labels of v12", y, sure | True), ("decided ones fixed", fixed, sure | True), ("+ undecided left out", fixed, sure)):
        k = np.flatnonzero(m)
        boot = np.array([(at_found(t, q, b), at_found(s, q, b)) for b in (rng.choice(k, len(k)) for _ in range(500))])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        print(f"{name:22s} {int((~q[k]).sum())} modest, {int(q[k].sum())} of level 3; modest covered at {FOUND:.0%} found: teachers {at_found(t, q, k):.1%} ({lo[0]:.1%}-{hi[0]:.1%}), phone model {at_found(s, q, k):.1%} ({lo[1]:.1%}-{hi[1]:.1%})")


if __name__ == "__main__":
    {"list": make, "report": report, "again": again}[sys.argv[1]]()
