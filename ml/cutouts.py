"""Person cut-outs (RGBA, no background) for synthetic screens: stickers, frameless photos, people on banners.

Segmentation: rembg's u2net_human_seg ONNX model (MIT / Apache-2.0), run directly with onnxruntime on the PC.
Training data only: the model never ships in the app. Source photos: Open Images people photos (CC BY),
already in ml/data/openimages. Every 6th source (md5 of the file name) goes to test/, the rest to train/, so the
synthetic test screens never show a person the model trained on.

    ml/.venv/Scripts/python ml/cutouts.py ml/out/cutouts [--n 3000]
"""
import argparse
import glob
import hashlib
import os
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL = "ml/out/models/rembg/u2net_human_seg.onnx"
SRC = sorted(glob.glob("ml/data/openimages/img_train/*.jpg") + glob.glob("ml/data/openimages/img/*.jpg"))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def is_test(path):
    return int(hashlib.md5(os.path.basename(path).encode()).hexdigest(), 16) % 6 == 0


def segment(sess, im):
    x = np.asarray(im.convert("RGB").resize((320, 320), Image.LANCZOS), np.float32)
    x = x / max(float(x.max()), 1e-6)
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    out = (out - out.min()) / max(float(out.max() - out.min()), 1e-6)
    return np.asarray(Image.fromarray((out * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR))


def keep(alpha):
    """A usable cut-out: the person fills 8-75% of the photo, the mask is confident (few half-transparent
    pixels) and not glued to more than one photo edge (a person cut by the frame looks odd as a sticker,
    but is still allowed once)."""
    a = alpha.astype(np.float32) / 255
    fg = a > 0.5
    share = fg.mean()
    if not 0.08 <= share <= 0.75:
        return False
    if ((a > 0.15) & (a < 0.85)).mean() > 0.25 * share:
        return False
    edges = [fg[0].mean(), fg[-1].mean(), fg[:, 0].mean(), fg[:, -1].mean()]
    return sum(e > 0.15 for e in edges) <= 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=3000, help="source photos to try")
    a = ap.parse_args()
    for d in ("train", "test"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
    sess = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    paths = [SRC[i] for i in rng.permutation(len(SRC))[:a.n]]
    t0, kept = time.time(), {"train": 0, "test": 0}
    for i, p in enumerate(paths):
        name = os.path.splitext(os.path.basename(p))[0]
        part = "test" if is_test(p) else "train"
        dst = f"{a.out}/{part}/{name}.png"
        if os.path.exists(dst):
            kept[part] += 1
            continue
        im = Image.open(p).convert("RGB")
        im.thumbnail((640, 640))
        alpha = segment(sess, im)
        if keep(alpha):
            ys, xs = np.nonzero(alpha > 128)
            box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            rgba = im.copy()
            rgba.putalpha(Image.fromarray(alpha))
            rgba.crop(box).save(dst, optimize=True)
            kept[part] += 1
        if i % 200 == 199:
            print(f"{i + 1}/{len(paths)} kept {kept} ({time.time() - t0:.0f}s)", flush=True)
    print("done", kept, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
