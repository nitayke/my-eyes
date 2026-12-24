"""How far is a student from its teachers on images it never saw? Locked v7, cached scores (locked_test.py eval, score_teacher.py). ~10 s.

    ml/.venv/Scripts/python ml/teacher_distance.py f24,f26,f19 [--teachers ft8,ft10,ft11]

Distance = the student's cross-entropy against the teachers' averaged probabilities minus that of a perfect copy (KL, in 1/1000 nat), mean over
the outputs. Every image counts, not only those near a threshold, so it separates two trainings with far less noise than recall / false covers
(paired bootstrap against the first model). It says nothing about the teachers' own mistakes: decide on compare_students.py."""
import argparse
import json
import os

import numpy as np

from locked_test import MANIFEST

OUT = ("woman", "casual", "reveal", "manpart", "nude", "strong")


def cached(n):
    for v in ("v7", "v6", "v5", "v4"):
        p = f"ml/out/locked_{v}_scores_{n}.json"
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
    raise SystemExit(f"no cached scores for {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models")
    ap.add_argument("--teachers", default="ft8,ft10,ft11")
    a = ap.parse_args()
    names, tn = a.models.split(","), a.teachers.split(",")
    S = {n: cached(n) for n in names + tn}
    rows = [r for r in map(json.loads, open(MANIFEST, encoding="utf-8")) if all(r["sha1"] in s for s in S.values())]
    X = {n: np.clip(np.array([S[n][r["sha1"]][:6] for r in rows], float), 5e-4, 1 - 5e-4) for n in S}
    w = np.array([[1, 1, 1, 1, 1, 1] if n == "ft8" else [1, 2, 2, 1, 1, 1] for n in tn], float)  # ft8 learned the old level 3
    t = 1 / (1 + np.exp(-sum(k * np.log(X[n] / (1 - X[n])) for k, n in zip(w / w.sum(0), tn))))
    kl = {n: 1000 * (t * np.log(t / X[n]) + (1 - t) * np.log((1 - t) / (1 - X[n]))) for n in names}
    st, cat = np.array([r["set"] for r in rows]), np.array([r["cat"] for r in rows])
    phone = np.isin(st, ("phone4", "phone"))
    rng = np.random.default_rng(0)
    print(f"{len(rows)} images, teachers {a.teachers}")
    for name, m in (("phone regions", phone), ("  no person", phone & (cat == "no_person")), ("  modest woman", phone & (cat == "modest_woman")),
                    ("  man", phone & (cat == "man")), ("  L2 strong", phone & (cat == "l2_strong")), ("web photos", ~phone)):
        i = np.where(m)[0]
        b = rng.choice(i, (1000, len(i)))
        print(f"{name} ({len(i)})")
        for n in names:
            d = kl[n].mean(1) - kl[names[0]].mean(1)
            lo, hi = np.percentile(d[b].mean(1), [2.5, 97.5])
            print(f"   {n:6s} {kl[n][i].mean():6.1f}  " + " ".join(f"{o} {v:5.1f}" for o, v in zip(OUT, kl[n][i].mean(0)))
                  + ("" if n == names[0] else f" | diff {d[i].mean():+.1f} [{lo:+.1f}, {hi:+.1f}]{'*' if lo > 0 or hi < 0 else ''}"))


if __name__ == "__main__":
    main()
