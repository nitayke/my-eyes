"""Face finder of the small-child check: MediaPipe BlazeFace full range (Apache 2.0, 192 x 192, one anchor in each cell of 48 x 48)."""
import cv2
import numpy as np

SIZE, GRID = 192, 48
MIN_SCORE, NMS = 0.5, 0.3
CROP = 1.15    # the square cut for the age model: this many times the longer side of the face box
AGE_SIZE = 112


class Faces:
    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter
        self.i = Interpreter(path, num_threads=1)
        self.i.allocate_tensors()
        self.x = self.i.get_input_details()[0]["index"]
        out = self.i.get_output_details()
        self.box = next(d["index"] for d in out if d["shape"][-1] == 16)
        self.score = next(d["index"] for d in out if d["shape"][-1] == 1)

    def find(self, rgb):
        """[(score, left, top, right, bottom)] in pixels of the picture, best first."""
        h, w = rgb.shape[:2]
        s = SIZE / max(h, w)
        dw, dh = max(1, int(w * s)), max(1, int(h * s))
        t = np.zeros((SIZE, SIZE, 3), np.uint8)
        t[:dh, :dw] = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA)
        self.i.set_tensor(self.x, (t.astype(np.float32) / 127.5 - 1)[None])
        self.i.invoke()
        p = 1 / (1 + np.exp(-np.clip(self.i.get_tensor(self.score)[0, :, 0], -100, 100)))
        b = self.i.get_tensor(self.box)[0]
        got = []
        for k in np.argsort(-p):
            if p[k] < MIN_SCORE:
                break
            cx, cy = b[k, 0] + (k % GRID + .5) * SIZE / GRID, b[k, 1] + (k // GRID + .5) * SIZE / GRID
            bw, bh = b[k, 2], b[k, 3]
            r = (float(p[k]), *(float(v / s) for v in (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)))
            if all(iou(r, o) < NMS for o in got):
                got.append(r)
        return got


def iou(a, b):
    w, h = min(a[3], b[3]) - max(a[1], b[1]), min(a[4], b[4]) - max(a[2], b[2])
    if w <= 0 or h <= 0:
        return 0.
    i = w * h
    return i / ((a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - i)


def cut(rgb, f, size=AGE_SIZE, scale=CROP):
    """The square around a face, black where it leaves the picture."""
    cx, cy, half = (f[1] + f[3]) / 2, (f[2] + f[4]) / 2, max(f[3] - f[1], f[4] - f[2]) * scale / 2
    m = np.array([[size / (2 * half), 0, size / 2 - cx * size / (2 * half)], [0, size / (2 * half), size / 2 - cy * size / (2 * half)]], np.float32)
    return cv2.warpAffine(rgb, m, (size, size), flags=cv2.INTER_AREA if 2 * half > size else cv2.INTER_LINEAR)
