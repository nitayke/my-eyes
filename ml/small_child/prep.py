"""FairFace (faces only, CC BY 4.0) -> face cuts as the app makes them.   python prep.py FAIRFACE_DIR LABELS_DIR FACE_MODEL OUT_DIR"""
import csv
import multiprocessing as mp
import os
import sys

import cv2
import numpy as np

from face import Faces, cut

AGES = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "more than 70"]
KEEP = 160  # twice the face box, wider than the cut for the age, so that the training can move and turn it
root, labels, model, out = sys.argv[1:5]


def start():
    global net
    cv2.setNumThreads(1)
    net = Faces(model)


def one(r):
    im = cv2.imread(os.path.join(root, r["file"]))
    if im is None:
        return None
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    wide = np.zeros((2 * h, 2 * w, 3), np.uint8)  # the face fills these pictures, the finder wants room around it
    wide[h // 2:h // 2 + h, w // 2:w // 2 + w] = im
    f = net.find(wide)
    return cut(wide, f[0], KEEP, 2.0) if f else None


if __name__ == "__main__":
    os.makedirs(out, exist_ok=True)
    for part in ("val", "train"):
        rows = list(csv.DictReader(open(f"{labels}/fairface_label_{part}.csv")))
        with mp.Pool(os.cpu_count(), start) as p:
            got = p.map(one, rows, chunksize=64)
        ok = [i for i, g in enumerate(got) if g is not None]
        np.save(f"{out}/{part}_x.npy", np.stack([got[i] for i in ok]))
        np.save(f"{out}/{part}_y.npy", np.array([AGES.index(rows[i]["age"]) for i in ok]))
        miss = [rows[i]["age"] for i, g in enumerate(got) if g is None]
        print(part, len(ok), "of", len(rows), "with a face; missed by age:", {a: miss.count(a) for a in AGES}, flush=True)
