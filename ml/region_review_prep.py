"""Region-finder review on real phone screens (21 Dec 2026): draws the regions the app found (scan.json `regions`, the
classifier's inputs) as numbered boxes on the clean frame, for an agent to judge: which boxes are not photos, which
merge several photos or cut one, and which photos got no box (misses). Stratified sample per query.

    ml/.venv/Scripts/python ml/region_review_prep.py [dump root] [out] [per query]
Defaults: apps/android-spike/tools/build/v4_phone -> apps/android-spike/tools/build/region_review, 4 screens per query.
"""
import glob
import json
import os
import random
import sys

from PIL import Image, ImageDraw, ImageFont

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LONG_SIDE = 2460
COLORS = ["#ff0000", "#00c000", "#0060ff", "#ff00ff", "#ff8000", "#00c0c0"]


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "apps/android-spike/tools/build/v4_phone"
    out = sys.argv[2] if len(sys.argv) > 2 else "apps/android-spike/tools/build/region_review"
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    os.makedirs(f"{out}/img", exist_ok=True)
    rnd = random.Random(0)
    try:
        font = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    rows = []
    for q in sorted(os.listdir(root)):
        scans = sorted(glob.glob(f"{root}/{q}/*/scan.json"))
        for scan in rnd.sample(scans, min(per, len(scans))):
            d = os.path.dirname(scan)
            s = json.load(open(scan, encoding="utf-8"))
            im = Image.open(f"{d}/screen.jpg").convert("RGB")
            k = max(im.size) / LONG_SIDE
            dr = ImageDraw.Draw(im)
            boxes = []
            for j, (x0, y0, x1, y1) in enumerate(s.get("regions", [])):
                b = [round(x0 * k), round(y0 * k), round(x1 * k), round(y1 * k)]
                c = COLORS[j % len(COLORS)]
                dr.rectangle(b, outline=c, width=5)
                dr.rectangle([b[0], b[1], b[0] + 44, b[1] + 40], fill=c)
                dr.text((b[0] + 8, b[1] + 2), str(j + 1), fill="white", font=font)
                boxes.append(b)
            i = f"{q}_{os.path.basename(d)}"
            im.save(f"{out}/img/{i}.jpg", quality=85)
            rows.append(dict(id=i, pkg=s.get("pkg"), finder=s.get("finder"), n_boxes=len(boxes),
                             path=os.path.abspath(f"{out}/img/{i}.jpg")))
    json.dump(rows, open(f"{out}/manifest.json", "w", newline="\n"), indent=0)
    for b in range(0, len(rows), 50):
        with open(f"{out}/batch_{b // 50 + 1:02d}.txt", "w", newline="\n") as f:
            for r in rows[b:b + 50]:
                f.write(f"{r['id']}\t{r['path']}\t{r['n_boxes']}\n")
    print(f"{len(rows)} screens, {sum(r['n_boxes'] for r in rows)} boxes, {(len(rows) + 49) // 50} batches in {out}")


if __name__ == "__main__":
    main()
