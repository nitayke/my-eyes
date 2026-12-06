"""Cut the phone-resolution test screens (ml/make_screen_test_hr.py) into regions with the app's region splitter.

RE-RUNNABLE: PhotoRegions (PhotoRegions.kt, run on the JVM via apps/android-spike/tools/photo_regions.py) is not final.
Rerun this whenever it changes; it WIPES ml/data/nude_screen_test_hr/regions/ and regenerates it from the
screens (img/ + labels.jsonl stay untouched). The screens and the oracle crops are the primary artifacts.

    ml/.venv/Scripts/python ml/screen_regions_hr.py
Writes regions/*.jpg (each region cropped from the full 1080x2460 screen, no resize), regions.jsonl and
screens_regions.jsonl. Regions are searched in the content area between the status and nav bars, like the app.

Region label rule (regions.jsonl: path, screen, src, group, layout, box, photo_frac, region_frac, has_photo, t_nude):
  photo_frac = area(region & photo box) / area(photo box); region_frac = same / area(region).
  has_photo = photo_frac >= 0.5 (the region holds at least half of the pasted test photo).
  t_nude = source t_nude if has_photo else 0 (fillers and UI are never nude).
Per screen (screens_regions.jsonl: screen, layout, group, t_nude, n_regions, best_frac, union_frac, miss):
  best_frac = max photo_frac; union_frac = share of the photo box covered by the union of all regions;
  miss = best_frac < 0.5: no region holds the photo, a recall loss before any model runs.
"""
import json
import os
import shutil
import sys
from collections import Counter

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "apps", "android-spike", "tools"))
import photo_regions as pr  # noqa: E402
from make_screen_test_hr import CONTENT, OUT  # noqa: E402


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a):
    return (a[2] - a[0]) * (a[3] - a[1])


def main():
    shutil.rmtree(f"{OUT}/regions", ignore_errors=True)
    os.makedirs(f"{OUT}/regions")
    screens = [json.loads(l) for l in open(f"{OUT}/labels.jsonl", encoding="utf-8")]
    regs, per = [], []
    for n, s in enumerate(screens):
        im = Image.open(s["path"]).convert("RGB")
        box = s["box"]
        regions = pr.find_regions(np.asarray(im), CONTENT)
        mask = np.zeros((box[3] - box[1], box[2] - box[0]), bool)
        best = 0.0
        stem = os.path.splitext(os.path.basename(s["path"]))[0]
        for k, g in enumerate(regions):
            ix = inter(g, box)
            pf = ix / area(box)
            best = max(best, pf)
            if ix:
                mask[max(0, g[1] - box[1]):g[3] - box[1], max(0, g[0] - box[0]):g[2] - box[0]] = True
            rp = f"{OUT}/regions/{stem}_r{k}.jpg"
            im.crop(g).save(rp, quality=92)
            regs.append(dict(path=rp, screen=s["path"], src=s["src"], group=s["group"], layout=s["layout"],
                             box=list(g), photo_frac=round(pf, 3), region_frac=round(ix / area(g), 3),
                             has_photo=pf >= 0.5, t_nude=s["t_nude"] if pf >= 0.5 else 0))
        per.append(dict(screen=s["path"], src=s["src"], group=s["group"], layout=s["layout"], t_nude=s["t_nude"],
                        n_regions=len(regions), best_frac=round(best, 3), union_frac=round(float(mask.mean()), 3),
                        miss=best < 0.5))
        if (n + 1) % 100 == 0:
            print(n + 1, "/", len(screens), flush=True)
    for name, rs in (("regions.jsonl", regs), ("screens_regions.jsonl", per)):
        with open(f"{OUT}/{name}", "w", encoding="utf-8", newline="\n") as f:
            for x in rs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(len(regs), "regions; holding the photo:", sum(x["has_photo"] for x in regs), "nude:", sum(x["t_nude"] for x in regs))
    print("regions per screen:", Counter(min(x["n_regions"], 10) for x in per))
    for lay in ("post", "grid3", "grid2", "article"):
        s = [x for x in per if x["layout"] == lay]
        print(f"{lay}: {len(s)} screens, misses {sum(x['miss'] for x in s)} "
              f"(nude {sum(x['miss'] for x in s if x['t_nude'])} of {sum(x['t_nude'] for x in s)}), "
              f"union<0.5 {sum(x['union_frac'] < 0.5 for x in s)}")
    q = (10, 25, 50, 75, 90)
    for name, rs in (("all", regs), ("holding the photo", [x for x in regs if x["has_photo"]])):
        sides = [max(x["box"][2] - x["box"][0], x["box"][3] - x["box"][1]) for x in rs]
        print(f"region max side p10/25/50/75/90 ({name}):", np.percentile(sides, q).astype(int).tolist())


if __name__ == "__main__":
    main()
