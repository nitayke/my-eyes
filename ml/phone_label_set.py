"""Cut the photo regions of phone dumps into a labeling set (docs/labeling-guide.md), near-duplicates
removed (the same video frame dumped twice). Phone data: stays on this PC, never sent to an API.

    ml/.venv/Scripts/python ml/phone_label_set.py apps/android-spike/tools/build/phone_test apps/android-spike/tools/build/label_set
    ml/.venv/Scripts/python ml/phone_label_set.py <root> <out> "*3"   # only these dump folders (a new round)
Writes <out>/img/<id>.jpg and <out>/index.json {id: {app, dump, region}}.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

LONG_SIDE = 2460  # Redmi 13; regions are in screen pixels, screen.jpg is downscaled
MIN_SIDE = 150


def main():
    root, out = sys.argv[1], sys.argv[2]
    apps = sys.argv[3] if len(sys.argv) > 3 else "*"
    os.makedirs(f"{out}/img", exist_ok=True)
    index, sigs = {}, []
    for scan in sorted(glob.glob(os.path.join(root, apps, "*", "scan.json"))):
        d = os.path.dirname(scan)
        app, dump = os.path.relpath(d, root).replace("\\", "/").split("/")
        s = json.load(open(scan, encoding="utf-8"))
        screen = Image.open(os.path.join(d, "screen.jpg")).convert("RGB")
        k = max(screen.size) / LONG_SIDE
        for r in s.get("regions", []):
            x0, y0, x1, y1 = r
            if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
                continue
            im = screen.crop((round(x0 * k), round(y0 * k), round(x1 * k), round(y1 * k)))
            sig = np.asarray(im.convert("L").resize((16, 16)), float)
            if any(np.abs(sig - o).mean() < 6 for o in sigs):  # near-duplicate of a region already kept
                continue
            sigs.append(sig)
            i = f"{app}_{dump}_{len(index):04d}"
            im.save(f"{out}/img/{i}.jpg", quality=92)
            index[i] = dict(app=app, dump=dump, region=r)
    json.dump(index, open(f"{out}/index.json", "w", newline="\n"), indent=1)
    from collections import Counter
    print(len(index), Counter(v["app"] for v in index.values()))


if __name__ == "__main__":
    main()
