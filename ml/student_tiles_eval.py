"""Does the student close the gap to the teacher when it sees the teacher's views (whole + 4 corner tiles,
60%)? Nudity AUC on nude_test / nude_screen_test, student whole vs student max(whole, tiles).

    ml/.venv/Scripts/python ml/student_tiles_eval.py ml/out/student_v6z/out/best.pt@large
"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("EVAL_PART", "all")
from dataset import nude_screen_test, nude_test  # noqa: E402
from phone_eval import student  # noqa: E402


def auc(s, y):
    y = np.asarray(y, bool)
    r = np.empty(len(s)); r[np.argsort(s)] = np.arange(1, len(s) + 1)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def main():
    f = student(sys.argv[1])
    for name, rows in (("clean", nude_test()), ("layouts", nude_screen_test())):
        W, T, y = [], [], []
        for r in rows:
            im = Image.open(r["path"]).convert("RGB")
            w, h = im.size
            cw, ch = int(w * .6), int(h * .6)
            crops = [im.crop((x, yy, x + cw, yy + ch)) for x in (0, w - cw) for yy in (0, h - ch)]
            s0 = f(im)[4]
            W.append(s0); T.append(max([s0] + [f(c)[4] for c in crops])); y.append(r["t_nude"])
        W, T, y = np.array(W), np.array(T), np.array(y)
        print(f"{name}: n={len(y)} pos={int(y.sum())} | whole AUC {auc(W, y):.3f} | max(whole, 4 tiles) AUC {auc(T, y):.3f}", flush=True)


if __name__ == "__main__":
    main()
