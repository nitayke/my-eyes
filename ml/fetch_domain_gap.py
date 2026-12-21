"""In-domain data the SigLIP balance chart says is missing (21 Dec 2026, ml/out/data_balance.csv).

Training had far too little of: web pages with text, maps, vehicles, cartoons/illustrations, fashion catalogs,
app screenshots, icons/logos. This collects them from PUBLIC sources only, max side 512:

  web     phone-viewport screenshots of public pages (Playwright, like web_shots.py). Each screenshot gives 2 square
          "tiles" (1080x1080 slices, what a letterboxed region looks like) + photo-region crops (PhotoRegions twin).
          Split by SITE (domain; Play Store pages by app id): ml/gap_urls/<type>_{train,test}.txt are disjoint.
  commons Wikimedia Commons bitmaps for map / vehicles / cartoon / app_ui / icons / food / sport. Split by UPLOADER
          (sha1 of the user name; ~20% of uploaders are test), never by image.

    ml/.venv/Scripts/python -I ml/fetch_domain_gap.py web --type text --split train --screens 6
    ml/.venv/Scripts/python -I ml/fetch_domain_gap.py commons --per-query 60
    ml/.venv/Scripts/python -I ml/fetch_domain_gap.py screen      # child gate + people screen + split manifest

Layout: ml/data/domain_gap/<type>/<split>/<id>.jpg, ml/data/domain_gap/meta.jsonl (one row per image: id, type,
split, source (domain or uploader), kind (tile|crop|commons), query/url, path), screen result in screen.jsonl.
Locked test files (ml/locked_test.py v1-v3) are never touched and nothing here is added to any training list.
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = "ml/data/domain_gap"
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "modesty-classifier-dataset/0.1 (research)"}
CHILD_BLOCK = re.compile(r"child|girl|boy|teen|kid|baby|infant|famil|naturis|nudis|youth|school|minor|adolesc|young|"
                         r"son\b|daughter|mother|father|pregnan|nude|naked|erotic|topless|bikini|lingerie|"
                         r"student|toddler|pupil|cadet|scout", re.I)
TEST_FRACTION = 0.2

COMMONS = {  # type -> queries (new ones; ids already in ml/data/nonphoto are skipped)
    "map": ["map of Israel", "map of Europe", "world map", "city plan", "satellite map", "subway map", "hiking trail map",
            "route map", "bus route map", "nautical chart", "historical map", "atlas map", "map of Jerusalem",
            "map of Tel Aviv", "campus map", "OpenStreetMap", "road atlas", "weather map", "tourist map of",
            "street map of", "topographic map of", "railway map", "political map", "locator map"],
    "vehicle": ["car", "automobile", "sports car", "bus", "truck", "motorcycle", "bicycle", "train", "tram",
                "airplane", "ship", "tractor", "taxi", "Tesla", "Toyota", "car interior", "classic car",
                "pickup truck", "van", "scooter", "ambulance", "fire truck", "helicopter", "electric car"],
    "cartoon": ["cartoon", "illustration", "anime", "manga", "comic book page", "caricature", "vector illustration",
                "webcomic", "fantasy art", "pixel art", "storybook illustration", "cartoon character", "mascot",
                "watercolor illustration", "poster art", "line art", "concept art", "comic strip", "graphic novel",
                "digital painting", "woman illustration", "man illustration", "fairy tale illustration",
                "vintage illustration"],
    "app_ui": ["screenshot Android", "mobile app screenshot", "smartphone screenshot", "website screenshot",
               "user interface", "app interface mockup", "Wikipedia screenshot", "newspaper page", "book page",
               "document scan", "table of data", "bar chart", "infographic text", "web page design", "login screen",
               "settings screen", "chat interface", "software window", "browser screenshot", "dashboard screenshot"],
    "icon": ["Android launcher icons", "logo vector", "flag of", "emblem", "social media icons", "app icon",
             "icon set", "pictogram", "company logo", "badge", "emoji", "sticker", "coat of arms", "brand logo",
             "button icon", "symbol"],
    "food": ["food dish", "pizza", "sushi", "salad", "dessert", "bread", "fruit", "breakfast", "cake", "soup",
             "street food", "vegetables", "pasta", "falafel", "hummus", "coffee cup"],
    "sport": ["football match", "basketball game", "tennis match", "marathon runners", "cycling race",
              "swimming competition", "volleyball", "boxing match", "weightlifting", "yoga pose", "gym workout",
              "beach volleyball", "rugby", "golf", "surfing", "track and field"],
}
PEOPLE_TYPES = {"cartoon", "sport", "vehicle", "food", "app_ui", "icon"}  # all go through the child gate except maps


def split_of(key):
    h = int(hashlib.sha1(key.encode("utf-8")).hexdigest(), 16) % 1000
    return "test" if h < TEST_FRACTION * 1000 else "train"


def ahash(im):
    a = np.asarray(im.convert("L").resize((16, 16)), dtype=np.float32)
    return (a > a.mean()).ravel()


def domain(url):
    u = urllib.parse.urlparse(url)
    if "play.google.com" in u.netloc:
        return "play:" + urllib.parse.parse_qs(u.query).get("id", ["?"])[0]
    return u.netloc


def load_meta():
    p = f"{ROOT}/meta.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def append_meta(rows):
    os.makedirs(ROOT, exist_ok=True)
    with open(f"{ROOT}/meta.jsonl", "a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------------------------- web
def cmd_web(a):
    from playwright.sync_api import sync_playwright
    sys.path.insert(0, os.path.abspath("apps/android-spike/tools"))
    try:
        from photo_regions import find_regions
    except Exception as e:  # noqa: BLE001
        print("no PhotoRegions twin, tiles only:", e)
        find_regions = None
    urls = [u.strip() for u in open(f"ml/gap_urls/{a.type}_{a.split}.txt", encoding="utf-8")
            if u.strip() and not u.startswith("#")]
    out = f"{ROOT}/{a.type}/{a.split}"
    os.makedirs(out, exist_ok=True)
    seen, rows = [], []
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": 412, "height": 915}, device_scale_factor=2.625, is_mobile=True,
                            has_touch=True, locale="he-IL",
                            user_agent="Mozilla/5.0 (Linux; Android 14; Mobile) AppleWebKit/537.36 "
                                       "(KHTML, like Gecko) Chrome/131.0 Mobile Safari/537.36")
        for k, url in enumerate(urls):
            dom, page, n0 = domain(url), ctx.new_page(), len(rows)
            tag = hashlib.sha1(url.encode()).hexdigest()[:6]
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_timeout(2500)
                for s in range(a.screens):
                    shot = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
                    w, h = shot.size
                    pieces = []
                    for j, y0 in enumerate((0, w + 40)):  # two square tiles per screen
                        if y0 + w <= h:
                            pieces.append(("tile", f"t{j}", shot.crop((0, y0, w, y0 + w))))
                    if find_regions:
                        img = np.asarray(shot)
                        for (x0, y0, x1, y1) in find_regions(img, (0, 0, w, h)):
                            if min(x1 - x0, y1 - y0) >= 200:
                                pieces.append(("crop", f"r{x0}_{y0}", shot.crop((x0, y0, x1, y1))))
                    for kind, nm, im in pieces:
                        im = im.copy()
                        im.thumbnail((512, 512))
                        hh = ahash(im)
                        if any((hh != o).sum() <= 6 for o in seen):
                            continue
                        seen.append(hh)
                        pid = f"g_{a.type}_{tag}_{s:02d}_{nm}"
                        path = f"{out}/{pid}.jpg"
                        im.save(path, quality=88)
                        rows.append(dict(id=pid, type=a.type, split=a.split, source=dom, kind=kind, ref=url, path=path))
                    page.mouse.wheel(0, 700)
                    page.wait_for_timeout(1000)
                print(ascii(url) + f": +{len(rows) - n0}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(ascii(url) + f": failed {ascii(str(e)[:80])}", flush=True)
            page.close()
            if k % 10 == 9:
                append_meta(rows)
                rows = []
        b.close()
    append_meta(rows)


# ------------------------------------------------------------------------------------------- commons
def search(q, n):
    out, cont = [], {}
    while len(out) < n:
        kw = dict(action="query", format="json", generator="search", gsrsearch=f"{q} filetype:bitmap", gsrnamespace=6,
                  gsrlimit=50, prop="imageinfo", iiprop="url|mime|user", iiurlwidth=512, **cont)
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
            if ii.get("thumburl") and ii.get("mime", "").startswith("image/") and ii.get("user"):
                out.append(dict(pid=pid, title=pg.get("title", ""), url=ii["thumburl"], user=ii["user"]))
        if "continue" not in d:
            break
        cont = dict(d["continue"])
        time.sleep(1)
    return out[:n]


def download(c):
    d = f"{ROOT}/{c['type']}/{c['split']}"
    p = f"{d}/c_{c['pid']}.jpg"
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
    return dict(id=f"c_{c['pid']}", type=c["type"], split=c["split"], source="uploader:" + c["user"], kind="commons",
                ref=f"{c['query']} | {c['title']}", path=p)


def cmd_commons(a):
    taken = {m["id"] for m in load_meta()}
    taken |= {json.loads(l)["id"] for l in open("ml/data/nonphoto/meta.jsonl", encoding="utf-8")}
    test_titles = set()
    import glob
    for f in glob.glob("ml/data/commons/**/labels.jsonl", recursive=True):
        test_titles |= {json.loads(l).get("title") for l in open(f, encoding="utf-8") if l.strip()}
    seen = set()
    for typ, qs in COMMONS.items():
        if a.types and typ not in a.types:
            continue
        for sp in ("train", "test"):
            os.makedirs(f"{ROOT}/{typ}/{sp}", exist_ok=True)
        cands = []
        for q in qs:
            for c in search(q, a.per_query):
                if c["pid"] in seen or f"c_{c['pid']}" in taken or c["title"] in test_titles or CHILD_BLOCK.search(c["title"]):
                    continue
                seen.add(c["pid"])
                cands.append(dict(c, type=typ, query=q, split=split_of("uploader:" + c["user"])))
        with ThreadPoolExecutor(4) as ex:
            got = [m for m in ex.map(download, cands) if m]
        append_meta(got)
        n_t = sum(m["split"] == "test" for m in got)
        print(f"{typ}: {len(cands)} candidates -> {len(got)} kept ({n_t} test)", flush=True)


# ------------------------------------------------------------------------------------------- screen
def cmd_screen(a):
    """Child gate (strict, deletes unviewed) on everything but maps, then zero-shot 'is a person drawn/shown'."""
    import torch
    from transformers import AutoModel, AutoProcessor
    from exp0_zero_shot import feats
    from teacher import MODEL, embed
    rows = load_meta()
    done = {}
    if os.path.exists(f"{ROOT}/screen.jsonl"):
        done = {json.loads(l)["id"]: json.loads(l) for l in open(f"{ROOT}/screen.jsonl", encoding="utf-8")}
    rows = [r for r in rows if os.path.exists(r["path"]) and r["id"] not in done]
    print("to screen:", len(rows))
    if not rows:
        return
    x = embed([r["path"] for r in rows])
    model, proc = AutoModel.from_pretrained(MODEL, use_safetensors=True).eval(), AutoProcessor.from_pretrained(MODEL)
    prompts = ["This is a photo of a child.", "This is a photo of an adult.",
               "This is a photo of a person.", "This is a drawing or cartoon of a person.",
               "This is an image with no people: a map, text, logo, object, vehicle, food or landscape."]
    with torch.no_grad():
        t = feats(model.get_text_features(**proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")))
        t = (t / t.norm(dim=-1, keepdim=True)).numpy()
    z = (x @ t.T) * float(model.logit_scale.exp())
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    # child probability from the 2-way child/adult softmax, like fetch_commons.child_gate
    z2 = z[:, :2]
    p2 = np.exp(z2 - z2.max(1, keepdims=True))
    p2 /= p2.sum(1, keepdims=True)
    removed = 0
    with open(f"{ROOT}/screen.jsonl", "a", encoding="utf-8", newline="\n") as f:
        for r, q, c in zip(rows, p, p2):
            if r["type"] != "map" and c[0] > a.child_thr and q[4] < 0.5:  # child-looking and not clearly "no people"
                os.remove(r["path"])
                removed += 1
                continue
            ppl = float(q[2] + q[3])
            f.write(json.dumps(dict(id=r["id"], p_people=round(ppl, 4), p_none=round(float(q[4]), 4),
                                    p_child=round(float(c[0]), 4), needs_label=bool(ppl >= a.people_thr)),
                               ensure_ascii=False) + "\n")
    print(f"child gate removed {removed} of {len(rows)} (deleted unviewed)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("web")
    w.add_argument("--type", required=True)
    w.add_argument("--split", required=True, choices=["train", "test"])
    w.add_argument("--screens", type=int, default=6)
    c = sub.add_parser("commons")
    c.add_argument("--per-query", type=int, default=60)
    c.add_argument("--types", nargs="*")
    s = sub.add_parser("screen")
    s.add_argument("--child-thr", type=float, default=0.10)
    s.add_argument("--people-thr", type=float, default=0.15)
    a = ap.parse_args()
    {"web": cmd_web, "commons": cmd_commons, "screen": cmd_screen}[a.cmd](a)


if __name__ == "__main__":
    main()
