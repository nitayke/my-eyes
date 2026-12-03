"""Is our classifier ready to replace NudeNet for nudity (spec 8.3)? Same test regions, both models.

    ml/.venv/Scripts/python ml/nudenet_compare.py ml/out/kaggle_v2/out/best.pt [ckpt2 ...]

NudeNet score per region = max over the explicit labels the app covers (Rules.kt `explicit`),
on one letterboxed 320 crop (pad right/bottom, like the app). Reports AUC, recall and false-cover
rate at the app thresholds (NudeNet 0.30, ours FilterService.THR_NUDE 0.3), our FPR at NudeNet's
recall, and the union (cover if either fires). Nudity positives: test rows with t_nude == 1.
The ONNX model is ml/out/nudenet_320n.onnx (AGPL weights, never committed).
"""
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import feed_test  # noqa: E402
from exp0_eval import auc  # noqa: E402

LABELS = ["FEMALE_GENITALIA_COVERED", "FACE_FEMALE", "BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED",
          "FEMALE_GENITALIA_EXPOSED", "MALE_BREAST_EXPOSED", "ANUS_EXPOSED", "FEET_EXPOSED",
          "BELLY_COVERED", "FEET_COVERED", "ARMPITS_COVERED", "ARMPITS_EXPOSED", "FACE_MALE",
          "BELLY_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_COVERED", "FEMALE_BREAST_COVERED", "BUTTOCKS_COVERED"]
EXPLICIT = [LABELS.index(l) for l in ("FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "FEMALE_BREAST_EXPOSED",
                                      "ANUS_EXPOSED", "BUTTOCKS_EXPOSED")]
CACHE = "ml/out/nudenet_test_scores.json"


def nudenet_scores(rows):
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = [r["path"] for r in rows if r["path"] not in cache]
    if todo:
        import onnxruntime as ort
        sess = ort.InferenceSession("ml/out/nudenet_320n.onnx", providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        for p in todo:
            im = Image.open(p).convert("RGB")
            s = 320 / max(im.size)
            im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BILINEAR)
            c = Image.new("RGB", (320, 320))
            c.paste(im, (0, 0))
            x = np.asarray(c, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
            out = sess.run(None, {name: x})[0][0]  # [4 + 18, N]
            cache[p] = float(out[4:][EXPLICIT].max())
        json.dump(cache, open(CACHE, "w"))
    return np.array([cache[r["path"]] for r in rows])


def rates(pred, y):
    return float(pred[y].mean()), float(pred[~y].mean())


def main():
    import torch
    from train_student import Net, evaluate
    rows = [r for r in feed_test() if r.get("t_nude") is not None]
    if os.path.exists("ml/data/nude_test/labels.jsonl"):  # dedicated nudity test (ml/fetch_nudity_test.py)
        rows += [json.loads(l) for l in open("ml/data/nude_test/labels.jsonl", encoding="utf-8")]
    y = np.array([r["t_nude"] for r in rows], bool)
    nn_s = nudenet_scores(rows)
    print(f"nudity test: {y.sum()} positives / {len(y)} regions")
    r_nn, f_nn = rates(nn_s >= 0.30, y)
    print(f"NudeNet   AUC {auc(nn_s, y.astype(float)):.3f} | at 0.30: recall {r_nn:.0%} false covers {f_nn:.0%}")
    for ck in sys.argv[1:]:
        net = Net("small")
        net.load_state_dict(torch.load(ck, map_location="cpu"))
        _, p = evaluate(net, rows)
        ours = p[:, 4]
        r_o, f_o = rates(ours >= 0.3, y)
        # our false covers at the threshold that matches NudeNet's recall
        thr = np.sort(ours[y])[int(np.floor((1 - r_nn) * y.sum()))] if r_nn < 1 else ours[y].min()
        _, f_match = rates(ours >= thr, y)
        r_u, f_u = rates((ours >= 0.3) | (nn_s >= 0.30), y)
        missed_both = int(((ours < 0.3) & (nn_s < 0.30) & y).sum())
        g = np.array([r.get("group", "feed/web/commons") for r in rows])
        per = " | ".join(f"{k}: NN {np.mean(nn_s[g == k] >= 0.3):.0%} ours {np.mean(ours[g == k] >= 0.3):.0%}"
                         for k in dict.fromkeys(g))
        print(f"{ck}\n  ours AUC {auc(ours, y.astype(float)):.3f} | at 0.3: recall {r_o:.0%} false covers {f_o:.0%}"
              f" | at NudeNet's recall: false covers {f_match:.0%}\n  union: recall {r_u:.0%} false covers {f_u:.0%}"
              f" | positives missed by both: {missed_both}\n  covered per group (0.3): {per}")


if __name__ == "__main__":
    main()
