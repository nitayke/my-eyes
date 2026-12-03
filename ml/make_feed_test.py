"""Photo-region crops from spike dumps -> feed TEST set (never trained on).

Consecutive samples overlap by half a screen, so the same photo shows up several times; crops are
de-duplicated with an 8x8 average hash (and a near-duplicate Hamming distance).

    ml/.venv/Scripts/python ml/make_feed_test.py apps/android-spike/tools/build/exp/ig_test ml/data/feed2/img
Then label with label_gemini.py --prompt-version 2 using two models (consensus = test labels).
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image


def ahash(im):
    a = np.asarray(im.convert("L").resize((8, 8)), dtype=np.float32)
    return (a > a.mean()).flatten()


def main(src, dst, screen_w=1080, min_side=120):
    os.makedirs(dst, exist_ok=True)
    seen, n = [], 0
    for d in sorted(glob.glob(os.path.join(src, "*"))):
        sp, ip = os.path.join(d, "scan.json"), os.path.join(d, "screen.jpg")
        if not (os.path.exists(sp) and os.path.exists(ip)):
            continue
        scan = json.load(open(sp, encoding="utf-8"))
        img = Image.open(ip).convert("RGB")
        s = img.width / screen_w
        ox, oy = scan.get("offset", [0, 0])
        for i, r in enumerate(scan.get("regions", [])):
            if min(r[2] - r[0], r[3] - r[1]) < min_side:
                continue
            crop = img.crop(tuple(int(round(v)) for v in ((r[0] - ox) * s, (r[1] - oy) * s, (r[2] - ox) * s, (r[3] - oy) * s)))
            h = ahash(crop)
            if any((h != o).sum() <= 6 for o in seen):
                continue
            seen.append(h)
            crop.save(os.path.join(dst, f"{os.path.basename(src)}_{os.path.basename(d)}_r{i}.jpg"), quality=92)
            n += 1
    print("unique regions:", n)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
