"""Leak check of a downloaded pack against every locked and held-out test image, on the PC, from hashes that the Kaggle job wrote next to the pack (the same three conditions as ml/test_leak.py).

    ml/.venv/Scripts/python ml/leak_sigs.py ml/out/f31_inputs/drop.json PACK_sigs.npz ...     # near-copies of a test image are added to the list of photos that no training may use
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_leak import COLOR_TOL, FINE_BITS, LEAK_BITS, POP  # noqa: E402

TEST = "ml/out/f27_inputs/test_sigs.npz"


def main(out, files):
    z = np.load(TEST)
    t64, t256, tcol = z["d64"], z["d256"], z["col"]
    drop = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else []
    n0 = len(drop)
    for f in files:
        z = np.load(f)
        d64, d256, col, paths = z["d64" if "d64" in z else "h64"], z["d256" if "d256" in z else "h256"], z["col"].astype(np.int16), z["paths"]
        found = []
        for i in range(len(d64)):
            c = np.flatnonzero(POP[t64 ^ d64[i]].sum(1) <= LEAK_BITS)
            if len(c) and ((POP[t256[c] ^ d256[i]].sum(1) <= FINE_BITS) & (np.abs(tcol[c] - col[i]).mean(1) <= COLOR_TOL)).any():
                found.append(str(paths[i]))
        drop += [p for p in found if p not in set(drop)]
        print(f"{f}: {len(d64)} pictures, {len(found)} near-copies of a test image", found[:5])
    json.dump(drop, open(out, "w", encoding="utf-8", newline="\n"))
    print(f"{out}: {n0} -> {len(drop)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
