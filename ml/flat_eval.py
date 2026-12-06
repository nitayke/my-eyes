"""False covers on screen furniture: the share of held-out synthetic negatives (ml/data/synth_neg_test:
flat colours, gradients, loading placeholders, chat bubbles, link cards, documents) that a model would cover
at the app thresholds, and the mean score per output and kind.

    ml/.venv/Scripts/python ml/flat_eval.py v3=ml/out/student_v3/out/best.pt v6z=ml/out/student_v6z/out/best.pt@large
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phone_eval import student, teacher  # noqa: E402

rows = [json.loads(l) for l in open("ml/data/synth_neg_test/labels.jsonl", encoding="utf-8")]
th = json.load(open("apps/android-spike/app/src/main/assets/modesty_320.json"))["thresholds"]
for spec in sys.argv[1:]:
    name, ck = spec.split("=", 1)
    f = teacher(ck[8:]) if ck.startswith("teacher:") else student(ck)
    S = np.array([f(Image.open(r["path"]).convert("RGB"))[:5] for r in rows], float)
    cover = (np.maximum(S[:, 2], S[:, 4]) >= th["t_reveal"]) | (S[:, 4] >= th["t_nude"]) | (S[:, 1] >= th["t_casual_at_l2"])
    by = defaultdict(list)
    for r, c in zip(rows, cover):
        by[r["kind"]].append(c)
    print(f"{name}: L2 covers on screen furniture {cover.mean():.0%} | mean w/c/r/m/n "
          + "/".join(f"{v:.2f}" for v in S.mean(0)) + " | by kind " + " ".join(f"{k} {np.mean(v):.0%}" for k, v in by.items()), flush=True)
