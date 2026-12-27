"""The drawings of ml/vast/make_jobs.py draw: what stays out of the training and what is drawn more often. On this PC, from the scores that the job wrote (as ml/f32_lists.py does for the social pictures).

    ml/.venv/Scripts/python ml/leak_sigs.py ml/out/vast/drop34.json ml/out/vast/draw_sigs.npz    # first: near-copies of test pictures
    ml/.venv/Scripts/python ml/draw_lists.py                                                     # -> drop34.json (added to), more34.json (f32's list and the drawings)

Out: drawings that the teachers call exposed and the phone model does not. More often: what the phone model covers at level 2 and the teachers clearly do not (x4), the same at level 3 (x2).
"""
import json
import os
from collections import Counter

import numpy as np

D = "ml/out/vast"
W, C, R, M, N, G = range(6)
z = np.load(f"{D}/draw_scores.npz")
own, big, paths, held, group = z["own"], z["teacher"], z["paths"].tolist(), z["held"].astype(bool), z["group"]
two, three = lambda v: np.maximum(v[:, G], v[:, N]), lambda v: np.maximum(v[:, C], v[:, R])  # noqa: E731
out, four = (two(big) > .5) & (two(own) < .15) & ~held, (two(own) > .25) & (two(big) < .15) & ~held
some = (three(own) > .3) & (three(big) < .1) & ~four & ~held
name = [os.path.basename(p) for p in paths]
drop = json.load(open(f"{D}/drop34.json", encoding="utf-8")) if os.path.exists(f"{D}/drop34.json") else []
leak, more = set(map(os.path.basename, drop)), json.load(open("ml/out/f32_inputs/more32.json", encoding="utf-8"))
for text, m in (("only the teachers call it exposed: out", out), ("only the phone model covers it at level 2: x4", four), ("only the phone model covers it at level 3: x2", some)):
    print(f"{text}: {int(m.sum())} of {int((~held).sum())}", dict(Counter(group[m].tolist())))
n0 = len(more)
more.update({n: 4.0 for n, k in zip(name, four) if k and n not in leak})
more.update({n: 2.0 for n, k in zip(name, some) if k and n not in leak})
drop = sorted(leak | {n for n, k in zip(name, out) if k})
print(f"near-copies of test pictures {len(leak)}, drop34.json {len(drop)} names, more34.json {n0} -> {len(more)}")
for f, v in (("drop34.json", drop), ("more34.json", more)):
    json.dump(v, open(f"{D}/{f}", "w", encoding="utf-8", newline="\n"))
