"""Draws a scan dump (screen.jpg + scan.json from the phone) for FP/FN review.

Usage: python tools/annotate_dump.py <dump dir> [<dump dir> ...] [--sheet out.png]

Legend: green = photo regions, red thick = what was covered, red thin = kept detections,
yellow = detections below threshold, magenta = body areas estimated from faces.
Coordinates in scan.json are screen pixels; screen.jpg is half size.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def annotate(d: Path) -> Image.Image:
    im = Image.open(d / "screen.jpg").convert("RGB")
    scan = json.loads((d / "scan.json").read_text())
    dr = ImageDraw.Draw(im)
    h = lambda b: [v / 2 for v in b]
    for r in scan["regions"]:
        dr.rectangle(h(r), outline=(0, 200, 0), width=2)
    for b in scan.get("synthetic", []):
        dr.rectangle(h(b), outline=(230, 0, 230), width=2)
    for det in scan.get("detections", []):
        color = (255, 40, 40) if det["kept"] else (255, 220, 0)
        b = h(det["box"])
        dr.rectangle(b, outline=color, width=1)
        dr.text((b[0] + 2, b[1] + 1), f'{det["label"].replace("female_", "f_")} {det["score"]:.2f}', fill=color)
    for c in scan["covers"]:
        dr.rectangle(h(c), outline=(255, 0, 0), width=4)
    dr.text((6, 6), f'{d.name}  covers={len(scan["covers"])} dets={len(scan.get("detections", []))}', fill=(255, 255, 255))
    return im


def main() -> None:
    args = sys.argv[1:]
    sheet = None
    if "--sheet" in args:
        i = args.index("--sheet"); sheet = Path(args[i + 1]); del args[i:i + 2]
    images = []
    for a in args:
        d = Path(a)
        if not (d / "scan.json").exists():
            print(f"skip {d}: no scan.json"); continue
        im = annotate(d)
        im.save(d / "annotated.png")
        images.append(im)
    if sheet and images:
        w, hgt = images[0].size
        out = Image.new("RGB", (w * len(images), hgt), "black")
        for k, im in enumerate(images):
            out.paste(im, (k * w, 0))
        out.save(sheet)
        print(f"wrote {sheet}")


if __name__ == "__main__":
    main()
