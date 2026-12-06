"""Review sheets for app screens: PhotoRegions (the app's Kotlin, via photo_regions.py) drawn on each screen.

    ml/.venv/Scripts/python apps/android-spike/tools/app_bench_sheets.py <dir with *.png> [per_sheet]
Writes <dir>/sheets/sheet_XX.jpg (green = regions, label = index) and <dir>/regions.jsonl. Content rect =
the screen minus the Redmi 13 status (104 px) and navigation (68 px) bars, as in the app.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import photo_regions as pr  # noqa: E402

STATUS, NAV = 104, 68


def main():
    d = sys.argv[1]
    per = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    files = sorted(glob.glob(os.path.join(d, "*.png")))
    os.makedirs(os.path.join(d, "sheets"), exist_ok=True)
    font = ImageFont.load_default(size=48)
    thumbs = []
    with open(os.path.join(d, "regions.jsonl"), "w", encoding="utf-8", newline="\n") as out:
        for f in files:
            im = Image.open(f).convert("RGB")
            regs = pr.find_regions(np.asarray(im), (0, STATUS, im.width, im.height - NAV))
            out.write(json.dumps({"file": os.path.basename(f), "regions": regs}) + "\n")
            dr = ImageDraw.Draw(im)
            for i, r in enumerate(regs):
                dr.rectangle(r, outline=(0, 255, 0), width=10)
                dr.text((r[0] + 14, r[1] + 10), str(i), fill=(255, 0, 255), font=font)
            dr.text((20, STATUS + 10), os.path.basename(f), fill=(255, 0, 0), font=font)
            im.thumbnail((540, 1230))
            thumbs.append(im)
    for k in range(0, len(thumbs), per):
        part = thumbs[k:k + per]
        sheet = Image.new("RGB", (550 * len(part), 1230), "black")
        for i, im in enumerate(part):
            sheet.paste(im, (i * 550, 0))
        sheet.save(os.path.join(d, "sheets", f"sheet_{k // per:02d}.jpg"), quality=82)
    print(len(files), "screens,", (len(thumbs) + per - 1) // per, "sheets")


if __name__ == "__main__":
    main()
