"""False-cover check on negatives only: 300 locked synthetic UI icons + the developer's FP reports kept as TEST.

    ml/.venv/Scripts/python -I ml/fp_icons_eval.py ml/out/f13_.../best_ema.pt ml/out/f14_.../best_ema.pt ...

Sets (all negatives, so only a cover rate is meaningful, no AUC):
  - icons: ml/data/synth_icons/test_locked.jsonl (300 Noto Emoji / WhatsApp-style UI icons, never trained on).
  - fp_test: ml/data/collector/dev_fp_test (split "test": FP reports pulled from Supabase on 18 Dec 2026, region
    crops of photos the app covered wrongly; 9 with an image). Never train on this folder.
Cover rule = FilterService.why() with the shipped `thresholds` of modesty_320.json (balanced) and the strict/relaxed
presets: L1 = nude >= tn; L2 = L1 or (woman >= 0.40 and strong >= ts).
"""
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import TARGETS  # noqa: E402
from phone_eval import student  # noqa: E402

J = {t: TARGETS.index(t) for t in ("t_woman", "t_nude", "t_strong")}
CFG = json.load(open("apps/android-spike/app/src/main/assets/modesty_320.json", encoding="utf-8"))
RULES = {"balanced": CFG["thresholds"], **CFG["presets"]}


def load_sets():
    icons = [json.loads(l)["path"] for l in open("ml/data/synth_icons/test_locked.jsonl", encoding="utf-8") if l.strip()]
    d = "ml/data/collector/dev_fp_test"
    fp = []
    for l in open(f"{d}/index.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r.get("image"):
            fp.append(f"{d}/{r['id']}.jpg")
    return {"icons": icons, "fp_test": fp}


def covers(S, th):
    l1 = S[:, J["t_nude"]] >= th["t_nude"]
    l2 = l1 | ((S[:, J["t_woman"]] >= 0.40) & (S[:, J["t_strong"]] >= th["t_strong"]))
    return l1, l2


def main():
    sets = load_sets()
    for ck in sys.argv[1:]:
        f = student(ck)
        print(f"== {ck}")
        for name, paths in sets.items():
            S = np.array([f(Image.open(p).convert("RGB")) for p in paths])
            for rn, th in RULES.items():
                l1, l2 = covers(S, th)
                print(f"  {name:8s} n={len(paths):3d} {rn:8s} L1 cover {int(l1.sum()):3d} ({l1.mean():.1%})  L2 cover {int(l2.sum()):3d} ({l2.mean():.1%})")
            print(f"  {name:8s} mean scores: " + " ".join(f"{t}={S[:, j].mean():.3f}" for t, j in J.items()))


if __name__ == "__main__":
    main()
