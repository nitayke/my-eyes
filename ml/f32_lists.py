"""Before f32 (27 Dec 2026): what of the social pictures (ml/kaggle_social) stays out of the training, and what is drawn more often. On this PC, from the scores that the job wrote; no picture is needed.

    ml/.venv/Scripts/python ml/leak_sigs.py ml/out/f32_inputs/drop32.json ml/out/social/soc_sigs.npz     # first: near-copies of test pictures
    ml/.venv/Scripts/python ml/f32_lists.py [--write]                                                    # -> drop32.json (added to), more32.json (f31's list and the social pictures)

Out: pictures that the teachers call exposed and the phone model does not (three of four of these on web pictures are the teachers' mistakes: clothes without a person, sleeveless tops; RESULTS.md, 27 Dec 2026).
More often: what the phone model covers and the teachers clearly do not. Level 2 first (x4), then level 3 (x3).
"""
import json
import os
import re
import sys
from collections import Counter

import numpy as np

S, OUT = "ml/out/social/soc_scores.npz", "ml/out/f32_inputs"
W, C, R, M, N, G = range(6)


def main():
    z = np.load(S)
    own, big, paths, held = z["own"], z["teacher"], z["paths"].tolist(), z["held"].astype(bool)
    group = z["group"].tolist() if "group" in z.files else [re.sub(r"_\d+_\d+\.jpg$", "", os.path.basename(p)) for p in paths]
    level2, level3 = lambda v: np.maximum(v[:, G], v[:, N]), lambda v: np.maximum(v[:, C], v[:, R])  # noqa: E731
    out = (level2(big) > .5) & (level2(own) < .15) & ~held
    four = (level2(own) > .3) & (level2(big) < .15) & ~held
    three = (level3(own) > .3) & (level3(big) < .1) & (big[:, W] > .3) & ~four & ~held
    for n, m in (("the teachers call it exposed, the phone model does not: out", out), ("only the phone model covers it at level 2: x4", four), ("only the phone model covers it at level 3: x3", three)):
        print(f"{n}: {int(m.sum())} of {int((~held).sum())}", dict(Counter(g for g, k in zip(group, m) if k)))
    drop = json.load(open(f"{OUT}/drop32.json", encoding="utf-8")) if os.path.exists(f"{OUT}/drop32.json") else []
    name = [os.path.basename(p) for p in paths]
    leak = set(map(os.path.basename, drop))
    drop = sorted(leak | {n for n, k in zip(name, out) if k})
    more = json.load(open("ml/out/f31_inputs/more.json", encoding="utf-8"))
    n0 = len(more)
    more.update({n: 4.0 for n, k in zip(name, four) if k and n not in leak})
    more.update({n: 3.0 for n, k in zip(name, three) if k and n not in leak})
    print(f"drop32.json: {len(leak)} -> {len(drop)} names | more32.json: {n0} of f31 -> {len(more)}")
    if "--write" in sys.argv:
        for f, v in (("drop32.json", drop), ("more32.json", more)):
            json.dump(v, open(f"{OUT}/{f}", "w", encoding="utf-8", newline="\n"))
            print("written", f"{OUT}/{f}")


if __name__ == "__main__":
    main()
