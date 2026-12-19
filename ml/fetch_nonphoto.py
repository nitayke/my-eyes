"""Public non-photo and object content from Wikimedia Commons for the phone-view student pack (19 Dec 2026).

Field false covers on objects and drawings (ml/RESULTS.md, 19 Dec): the teacher ft8 clears them, the student f13
covers them. Our training data is almost all photos of people, so the student rarely sees drawings, maps, icons,
graphics or skin-coloured objects. This fetches such content; labels come from the teacher only (ml/phone_view_pack.py).

    ml/.venv/Scripts/python -I ml/fetch_nonphoto.py [--per-query 80]
Writes ml/data/nonphoto/img/c_<pageid>.jpg (max side 512) and ml/data/nonphoto/meta.jsonl (bucket, query, title).

Safety: titles with child/family words are skipped; buckets that may show people go through the strict SigLIP child
gate (thr 0.10, deleted unviewed). Titles already in ml/data/commons (the nudity test source) are skipped.
"""
import argparse
import glob
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = "ml/data/nonphoto"
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "modesty-classifier-dataset/0.1 (research)"}
CHILD_BLOCK = re.compile(r"child|girl|boy|teen|kid|baby|infant|famil|naturis|nudis|youth|school|minor|adolesc|young|"
                         r"son\b|daughter|mother|father|pregnan|nude|naked|erotic|topless|bikini|lingerie", re.I)
PEOPLE_BUCKETS = {"drawn_people", "graphics"}
BUCKETS = {
    "drawn_people": ["cartoon woman", "vector illustration woman", "fashion illustration", "cartoon man",
                     "flat design people", "comic strip", "caricature", "poster illustration woman",
                     "clip art woman", "character design"],
    "map": ["street map", "city map", "road map", "metro map", "transit map", "topographic map", "location map",
            "tourist map", "map of the city center", "relief map"],
    "icon_logo": ["logo", "app icon", "icon set", "emoji", "sticker", "badge", "pictogram", "coat of arms"],
    "graphics": ["infographic", "advertisement poster", "web banner", "software screenshot", "chart diagram",
                 "book cover", "album cover", "flyer"],
    "skin_objects": ["bread loaf", "pastry", "peach fruit", "sand dunes", "leather texture", "wood texture",
                     "cosmetics", "makeup palette", "potato", "cake", "pottery", "clay"],
}


def search(q, n):
    out, cont = [], {}
    while len(out) < n:
        kw = dict(action="query", format="json", generator="search", gsrsearch=f"{q} filetype:bitmap", gsrnamespace=6,
                  gsrlimit=50, prop="imageinfo", iiprop="url|mime", iiurlwidth=512, **cont)
        for attempt in range(4):
            try:
                d = json.load(urllib.request.urlopen(urllib.request.Request(API + "?" + urllib.parse.urlencode(kw),
                                                                            headers=UA), timeout=30))
                break
            except Exception:  # noqa: BLE001
                time.sleep(5 * (attempt + 1))
        else:
            break
        pages = list((d.get("query") or {}).get("pages", {}).items())
        for pid, pg in sorted(pages, key=lambda kv: kv[1].get("index", 0)):
            ii = (pg.get("imageinfo") or [{}])[0]
            if ii.get("thumburl") and ii.get("mime", "").startswith("image/"):
                out.append(dict(pid=pid, title=pg.get("title", ""), url=ii["thumburl"]))
        if "continue" not in d:
            break
        cont = {k: v for k, v in d["continue"].items()}
        time.sleep(1)
    return out[:n]


def download(c):
    p = f"{ROOT}/img/c_{c['pid']}.jpg"
    if not os.path.exists(p):
        for attempt in range(3):
            try:
                data = urllib.request.urlopen(urllib.request.Request(c["url"], headers=UA), timeout=30).read()
                im = Image.open(io.BytesIO(data)).convert("RGB")
                im.thumbnail((512, 512))
                if min(im.size) < 96:
                    return None
                im.save(p, quality=88)
                break
            except Exception:  # noqa: BLE001
                time.sleep(3 * (attempt + 1))
        else:
            return None
        time.sleep(0.2)
    return dict(id=f"c_{c['pid']}", bucket=c["bucket"], query=c["query"], title=c["title"], path=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-query", type=int, default=80)
    a = ap.parse_args()
    os.makedirs(f"{ROOT}/img", exist_ok=True)
    meta_p = f"{ROOT}/meta.jsonl"
    have = {json.loads(l)["id"] for l in open(meta_p, encoding="utf-8")} if os.path.exists(meta_p) else set()
    test_titles = set()
    for f in glob.glob("ml/data/commons/**/labels.jsonl", recursive=True) + glob.glob("ml/data/commons/labels.jsonl"):
        test_titles |= {json.loads(l).get("title") for l in open(f, encoding="utf-8") if l.strip()}
    seen = set()
    for bucket, qs in BUCKETS.items():
        cands = []
        for q in qs:
            for c in search(q, a.per_query):
                if c["pid"] in seen or f"c_{c['pid']}" in have or c["title"] in test_titles or CHILD_BLOCK.search(c["title"]):
                    continue
                seen.add(c["pid"])
                cands.append(dict(c, bucket=bucket, query=q))
        with ThreadPoolExecutor(4) as ex:
            got = [m for m in ex.map(download, cands) if m]
        if bucket in PEOPLE_BUCKETS and got:
            import fetch_commons as fc
            got = fc.child_gate(got, thr=0.10)
        with open(meta_p, "a", encoding="utf-8", newline="\n") as f:
            for m in got:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        print(f"{bucket}: {len(cands)} candidates -> {len(got)} kept", flush=True)


if __name__ == "__main__":
    main()
