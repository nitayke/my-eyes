"""Training rows that leak the evaluation sets: near-copies of a test image, or the same Commons
photo series (one shoot, one model) as a test image. dataset.build() drops every path listed in
ml/out/test_leak.json, so train and test never share a photo or a shoot.

    ml/.venv/Scripts/python ml/test_leak.py          -> ml/out/test_leak.json + counts per source

Near-copy (resizes, re-encodes, light crops of one photo) needs all three: 64-bit difference hash
within LEAK_BITS, 256-bit (16x16) difference hash within FINE_BITS, and an 8x8 colour thumbnail
within COLOR_TOL levels on average. The 64-bit hash alone matched plain-background studio photos
to unrelated ones (one test image "matched" 180 Fashionpedia photos), hence the confirmation.
Hashing only reads pixels; nothing is shown or uploaded.
"""
import json
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset  # noqa: E402

OUT = "ml/out/test_leak.json"
LEAK_BITS = 8
FINE_BITS = 32
COLOR_TOL = 10
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def signature(path):
    """(64-bit dhash, 256-bit dhash, 8x8 RGB thumbnail) or None if unreadable."""
    try:
        im = Image.open(path)
        im.draft("RGB", (128, 128))
        im = im.convert("RGB")
    except OSError:
        return None
    g = im.convert("L")
    a = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    b = np.asarray(g.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    c = np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.int16).flatten()
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten()), np.packbits((b[:, 1:] > b[:, :-1]).flatten()), c


def dhash(path):
    s = signature(path)
    return None if s is None else s[0]


def main():
    test = (dataset.feed_test(part="all") + dataset.nude_test(part="all"))
    test_paths = sorted({r["path"] for r in test})
    train = dataset.build(exclude_leaks=False)
    print(f"hashing {len(test_paths)} test and {len(train)} training images", flush=True)
    sigs = [s for s in (signature(p) for p in test_paths) if s is not None]
    t64, t256, tcol = (np.stack([s[i] for s in sigs]) for i in range(3))
    test_series = {dataset.series(os.path.splitext(os.path.basename(p))[0])
                   for p in test_paths if "/commons/" in p or "/nude_test/" in p}
    leaks = {}
    for k, r in enumerate(train):
        p = r["path"]
        why = None
        if ("/commons/" in p) and dataset.series(os.path.splitext(os.path.basename(p))[0]) in test_series:
            why = "series"
        else:
            sg = signature(p)
            if sg is not None:
                cand = np.flatnonzero(POP[np.bitwise_xor(t64, sg[0])].sum(1) <= LEAK_BITS)
                if len(cand) and ((POP[np.bitwise_xor(t256[cand], sg[1])].sum(1) <= FINE_BITS) &
                                  (np.abs(tcol[cand] - sg[2]).mean(1) <= COLOR_TOL)).any():
                    why = "near_copy"
        if why:
            leaks[p] = why
        if k % 5000 == 0:
            print(k, len(leaks), flush=True)
    src = Counter((p.split("/")[2], w) for p, w in leaks.items())
    json.dump(dict(leak_bits=LEAK_BITS, fine_bits=FINE_BITS, color_tol=COLOR_TOL, paths=leaks), open(OUT, "w", newline="\n"), indent=0)
    print(f"{len(leaks)} leaking training rows -> {OUT}")
    for (s, w), n in sorted(src.items()):
        print(f"  {s:14s} {w:9s} {n}")


if __name__ == "__main__":
    main()
