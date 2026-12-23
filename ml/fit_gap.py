"""Is a student error missing data or missing fit? Scores real-phone TRAINING regions (ft8 soft labels) with students. ~2 min on the PC.

    ml/.venv/Scripts/python ml/fit_gap.py [--n 350]

pack_r1 trained f19 and f21; pack_r2 trained only f21, so f19 on r2 = unseen data, f21 on r2 = seen data. A region counts when the
teacher is sure: "clear" = woman >= 0.5 and strong < 0.15; "strong" = woman >= 0.5 and strong >= 0.6. Reports how often the app's
L2 rule covers each. Covering many "clear" regions the student was TRAINED on means it does not fit them.
"""
import argparse
import json
import os
import random
import sys

os.environ.update(OUTPUTS="zones", LETTERBOX="stretch", HF_HUB_OFFLINE="1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from locked_test import wilson  # noqa: E402
from train_student import load_net  # noqa: E402

THR = dict(f19=(0.049, 0.323), f21=(0.035, 0.330))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=350)
    a = ap.parse_args()
    torch.set_num_threads(4)
    nets = {k: load_net(f"ml/out/{k}_kaggle/out/best_ema.pt").eval() for k in THR}
    for pack in ("pack_r1", "pack_r2"):
        rows = json.load(open(f"ml/data/phone_train/{pack}.json", encoding="utf-8"))
        g = {"clear": [r for r in rows if (r.get("soft_t_woman") or 0) >= 0.5 and (r.get("soft_t_strong") or 0) < 0.15 and (r.get("soft_t_nude") or 0) < 0.02],
             "strong": [r for r in rows if (r.get("soft_t_woman") or 0) >= 0.5 and (r.get("soft_t_strong") or 0) >= 0.6]}
        for name, v in g.items():
            total = len(v)
            v = random.Random(0).sample(v, min(a.n, total))
            x = [torch.from_numpy(np.asarray(Image.open(r["path"]).convert("RGB").resize((320, 320), Image.BILINEAR)).copy()).permute(2, 0, 1).float() / 255 for r in v]
            line = f"{pack} {name:6s} total {total:5d} sample {len(v)}"
            for k, net in nets.items():
                with torch.no_grad():
                    s = torch.cat([net(torch.stack(x[i:i + 32])) for i in range(0, len(x), 32)]).numpy()
                if s.min() < 0 or s.max() > 1:
                    s = 1 / (1 + np.exp(-s))
                tn, ts = THR[k]
                c = ((s[:, 4] >= tn) & (np.maximum(s[:, 0], s[:, 3]) >= 0.5)) | ((s[:, 0] >= 0.4) & (s[:, 5] >= ts))
                p, lo, hi = wilson(int(c.sum()), len(c))
                line += f" | {k} covers {p:.1%} [{lo:.1%}-{hi:.1%}] mean strong {s[:, 5].mean():.2f}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
