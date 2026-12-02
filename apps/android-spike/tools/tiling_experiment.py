"""Runs NudeNet 320n (ONNX) on a phone screenshot with different crop strategies.

Usage: python tools/tiling_experiment.py <screenshot.png> [x0 y0 x1 y1 of an image region]
Shows how object size in the model input changes what gets detected.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

import nudenet

LABELS = [
    "FEMALE_GENITALIA_COVERED", "FACE_FEMALE", "BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED", "MALE_BREAST_EXPOSED", "ANUS_EXPOSED", "FEET_EXPOSED",
    "BELLY_COVERED", "FEET_COVERED", "ARMPITS_COVERED", "ARMPITS_EXPOSED", "FACE_MALE",
    "BELLY_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_COVERED", "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
]
SESS = ort.InferenceSession(str(Path(nudenet.__file__).parent / "320n.onnx"),
                            providers=["CPUExecutionProvider"])


def detect(img: Image.Image, box, size=320, thr=0.25):
    """Letterbox `box` of `img` to size x size (pad right/bottom), return labels+scores."""
    crop = img.crop(box)
    s = size / max(crop.size)
    resized = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(resized, (0, 0))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    out = SESS.run(None, {SESS.get_inputs()[0].name: x})[0][0]   # [22, N]
    scores = out[4:]
    best = scores.max(0)
    keep = best > thr
    found = {}
    for c, sc in zip(scores[:, keep].argmax(0), best[keep]):
        found[LABELS[c]] = max(found.get(LABELS[c], 0), float(sc))
    return s, found


def show(name, img, boxes, size=320):
    total = {}
    for b in boxes:
        s, f = detect(img, b, size)
        for k, v in f.items():
            total[k] = max(total.get(k, 0), v)
    body = {k: v for k, v in total.items() if not k.startswith("FACE")}
    print(f"{name:42s} scale~{s:.2f}  body:{len(body)} classes  " +
          ", ".join(f"{k.lower()} {v:.2f}" for k, v in sorted(body.items(), key=lambda kv: -kv[1])))


def main() -> None:
    img = Image.open(sys.argv[1]).convert("RGB")
    W, H = img.size
    top, bot = 260, H - 90                        # rough status/nav bar removal
    ch = bot - top
    th = int(ch * 1.16 / 2)
    show("A. current: 2 full-width tiles", img, [(0, top, W, top + th), (0, bot - th, W, bot)])

    if len(sys.argv) == 6:
        x0, y0, x1, y1 = map(int, sys.argv[2:])
        w, h = x1 - x0, y1 - y0
        show("B. image region only, 1 tile", img, [(x0, y0, x1, y1)])
        ov = int(w * 0.15)
        show("C. image region, 2 side-by-side tiles", img,
             [(x0, y0, x0 + w // 2 + ov, y1), (x0 + w // 2 - ov, y0, x1, y1)])
        q = w // 3
        show("D. image region, 3 side-by-side tiles", img,
             [(x0 + i * q - (ov if i else 0), y0, min(x1, x0 + (i + 1) * q + ov), y1) for i in range(3)])
        show("E. image region, 1 tile at 640 input", img, [(x0, y0, x1, y1)], size=640)


if __name__ == "__main__":
    main()
