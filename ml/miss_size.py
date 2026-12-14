"""Which positives does the installed student miss at the app thresholds, and how big are they? (TODO task 9)

Scores the phone label sets (label_set + label_set_r3, all dev since 13 Dec) with a student, takes the app's
level-2 rule (modesty_320.json) and lists the level-2 positives it does not cover, with the region size on the
phone and the labels that make it positive. Writes ml/out/miss_size_<name>.jsonl (one row per positive) and a
contact sheet ml/out/miss_size_<name>.jpg of the misses, for viewing.

    ml/.venv/Scripts/python ml/miss_size.py v7=ml/out/student_v7/out/best.pt@large

Region size: the label_set crops come from screen.jpg at half the phone's pixels (PHONE_SCALE=2 in
phone_label_eval.py), so phone px = crop px * 2. The Redmi 13 screen is 1080 x 2460.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levels import l2_kind, targets  # noqa: E402
from phone_eval import student  # noqa: E402

BUILD = "apps/android-spike/tools/build"
SETS = ("label_set", "label_set_r3")
SCALE = 2
ZONES = ("swimwear_or_underwear", "breast_skin", "belly_skin", "back_skin", "shoulder_skin", "upper_thigh_skin",
         "chest_below_collarbone", "nudity", "implied_nudity")


def main():
    name, ckpt = sys.argv[1].split("=", 1)
    th = json.load(open("apps/android-spike/app/src/main/assets/modesty_320.json"))["thresholds"]
    f = student(ckpt)
    rows = []
    for s in SETS:
        for l in open(f"{BUILD}/{s}/labels_v4.jsonl", encoding="utf-8"):
            if not l.strip():
                continue
            a = json.loads(l)
            t = targets(a)
            if not t or not t["t_reveal"]:
                continue
            p = f"{BUILD}/{s}/img/{a['id']}.jpg"
            im = Image.open(p).convert("RGB")
            S = f(im)
            cov = (max(S[2], S[4]) >= th["t_reveal"] or S[1] >= th["t_casual_at_l2"] or S[4] >= th["t_nude"]
                   or (len(S) > 5 and S[5] >= th["t_strong"]))
            w, h = im.size
            rows.append(dict(id=a["id"], set=s, path=p, covered=bool(cov), kind=l2_kind(a) or "",
                             cut_off=bool(a.get("cut_off")), phone_w=w * SCALE, phone_h=h * SCALE,
                             area_pct=round(100 * w * h * SCALE * SCALE / (1080 * 2460), 1),
                             zones=[z for z in ZONES if a.get(z)], note=a.get("note", ""),
                             reveal=S[2], strong=S[5] if len(S) > 5 else None, casual=S[1]))
    out = f"ml/out/miss_size_{name}"
    with open(out + ".jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    miss = [r for r in rows if not r["covered"]]
    print(f"{name}: L2 positives {len(rows)} | covered {len(rows) - len(miss)} | missed {len(miss)} "
          f"(recall {100 * (len(rows) - len(miss)) / len(rows):.1f}%)")
    for grp, sel in (("all positives", rows), ("missed", miss)):
        a = np.array([r["area_pct"] for r in sel]); hh = np.array([r["phone_h"] for r in sel])
        print(f"  {grp:14s} area % of screen: median {np.median(a):.1f} | height px median {np.median(hh):.0f} | "
              f"cut off {sum(r['cut_off'] for r in sel)} | shoulders only {sum(r['kind'] == 'shoulders' for r in sel)}")
    for r in sorted(miss, key=lambda r: r["area_pct"]):
        print(f"  {r['id']:28s} {r['phone_w']:4d}x{r['phone_h']:<4d} {r['area_pct']:5.1f}% kind={r['kind']:9s} "
              f"cut={int(r['cut_off'])} reveal={r['reveal']:.2f} | {','.join(r['zones'])} | {r['note']}")
    # contact sheet of the misses, in the same order, each tile labeled with its id
    tiles = []
    for r in sorted(miss, key=lambda r: r["area_pct"]):
        im = Image.open(r["path"]).convert("RGB")
        im.thumbnail((240, 240))
        t = Image.new("RGB", (250, 270), "white")
        t.paste(im, (5, 5))
        ImageDraw.Draw(t).text((5, 250), f"{r['id']} {r['area_pct']}%", fill="black")
        tiles.append(t)
    if tiles:
        cols = 6
        sheet = Image.new("RGB", (250 * cols, 270 * ((len(tiles) + cols - 1) // cols)), "white")
        for i, t in enumerate(tiles):
            sheet.paste(t, (250 * (i % cols), 270 * (i // cols)))
        sheet.save(out + ".jpg", quality=85)


if __name__ == "__main__":
    main()
