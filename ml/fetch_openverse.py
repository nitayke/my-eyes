"""Diverse public training photos from Openverse (CC search over Flickr and other providers),
aimed at the classes our data lacks (3 Dec 2026 gap analysis).

    ml/.venv/Scripts/python -I ml/fetch_openverse.py [--buckets a,b] [--scale 1.0]
Writes ml/data/openverse/img/<id>.jpg (max side 512) and ml/data/openverse/meta.jsonl
(id, bucket, query, title, license, creator, landing url: attribution for CC BY / BY-SA).
Then label with Gemini Flash-Lite (prompt v2):
    ml/.venv/Scripts/python -I ml/label_gemini.py ml/data/openverse/img --out ml/data/openverse/labels_gemini_v2.jsonl --model gemini-3.5-flash-lite --prompt-version 2

Licenses: CC BY, BY-SA, CC0 and Public Domain Mark only (no NC, no ND). No category filter (it drops
most Flickr photos, which carry no category); drawings/art are skipped by the BLOCK words.
Wikimedia is excluded at the API: Commons files are our nudity TEST set and must not leak into
training. SAFETY (same as fetch_commons.py): titles/tags with child, family, naturist, art... words
are skipped; after download a SigLIP child gate deletes any image with child probability above
0.05 in the nudity bucket and above 0.3 elsewhere; Gemini additionally drops minors. Only counts
are reported (viewing adult images to label/debug is allowed since 4 Dec).
Bucket names are retrieval hints, NOT labels: every label comes from Gemini (or the teacher).
"""
import argparse
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_commons as fc  # noqa: E402

ROOT = "ml/data/openverse"
API = "https://api.openverse.org/v1/images/"
UA = {"User-Agent": "modesty-classifier-dataset/0.1 (research; contact via project)"}
# bucket -> (target count, mature, queries). Counts follow the gaps: men with skin indoors, modest
# women (hard negatives), strong exposure, nudity, and mixed scenes.
BUCKETS = {
    "men_skin": (450, False, ["shirtless man", "topless man", "shirtless guy", "man without shirt",
                              "shirtless selfie", "man in underwear", "man in boxers", "shirtless man indoors",
                              "shirtless man gym", "man swim trunks", "shirtless man bedroom", "bare chest man"]),
    "men_dressed": (250, False, ["man tank top", "man in shorts", "man t-shirt", "man suit",
                                 "male runner", "basketball player", "man selfie", "man at the beach"]),
    "women_modest": (450, False, ["woman long dress", "woman long skirt", "woman hijab", "orthodox jewish woman",
                                  "woman headscarf", "woman winter coat", "woman sweater", "modest fashion",
                                  "businesswoman", "woman long sleeves", "woman abaya", "bride modest dress"]),
    "women_casual": (300, False, ["woman t-shirt", "woman in shorts", "woman jeans t-shirt", "summer dress woman",
                                  "woman knee length dress", "woman short sleeves"]),
    "women_shoulders": (250, False, ["sleeveless dress", "woman tank top", "strapless dress",
                                     "off shoulder top", "woman sundress"]),
    "women_strong": (450, False, ["bikini", "woman swimsuit", "crop top", "lingerie", "miniskirt",
                                  "low cut dress", "woman sports bra", "woman bodysuit", "pool party",
                                  "woman in underwear", "beach woman sunbathing"]),
    "nude": (500, True, ["nude woman", "topless woman", "nude man", "naked man", "naked woman",
                         "nude portrait", "topless beach", "nude photography", "boudoir", "implied nude",
                         "nude model", "topless model"]),
    # 11 Dec 2026: dressed adults the level-2 filter covered for nothing on a real Facebook feed (brides, hooded
    # blankets / hoodies, winter clothes, travellers, stage portraits). No children, no families (BLOCK words).
    "fp_hard": (400, False, ["bride wedding dress", "bridal gown portrait", "wedding couple dancing",
                             "woman hooded blanket", "oversized hoodie woman", "woman winter scarf coat",
                             "woman wool sweater portrait", "woman walking airport backpack",
                             "traveler airport woman", "woman singer microphone stage", "woman wedding guest dress",
                             "woman scarf portrait", "woman pajamas cozy", "woman leggings hoodie"]),
    # 15 Dec 2026: a NEW shirtless-men pack (shirtless men covered as nudity at t_nude 0.20: 38% of 87 on nude_test
    # dev). Queries differ from men_skin; already-downloaded ids are skipped. Stricter child gate (0.1, see main).
    "men_skin2": (420, False, ["shirtless runner", "shirtless man beach volleyball", "shirtless surfer",
                               "shirtless man hiking", "shirtless man swimming pool", "shirtless man lake",
                               "shirtless bodybuilder", "shirtless man workout", "shirtless boxer",
                               "shirtless man mirror selfie", "shirtless man kitchen", "shirtless man sofa",
                               "shirtless man construction", "shirtless man festival", "shirtless man tattoo",
                               "shirtless man garden", "man sunbathing", "shirtless rower", "shirtless man sauna",
                               "shirtless man camping"]),
    # 15 Dec 2026: dressed men that look like short-video frames (TikTok covered 9 of 56 dressed men, `woman` 0.95+ on
    # close-ups, long hair, makeup). Same stricter child gate as men_skin2.
    "men_dressed2": (360, False, ["man selfie closeup", "man vlogging camera", "man long hair portrait",
                                  "man wearing makeup", "young man neon light portrait", "man dancing",
                                  "man earrings portrait", "man tank top", "man ring light", "male model portrait",
                                  "man face closeup smiling", "man laughing closeup", "man singing closeup",
                                  "man hoodie portrait", "man ponytail", "man curly hair portrait",
                                  "man streamer headset", "man filming himself phone"]),
    "scenes": (300, False, ["wedding party", "beach crowd", "house party", "concert crowd", "festival people",
                            "street market people", "office team", "gym workout", "pool people", "nightclub"]),
    # 18 Dec 2026: modest dresses/outfits (beige/white/floral/formal/indoor/outdoor) that trigger false t_strong
    # covers on WhatsApp/Facebook, plus UI/app icons & stickers that trigger false covers on chat icons.
    "fp_modest2": (450, False, ["woman beige dress", "woman white dress modest", "woman floral midi dress",
                                "woman modest evening gown", "woman knit sweater skirt", "woman blazer blouse portrait",
                                "woman cardigan outdoor", "woman turtleneck portrait", "woman sitting cafe modest",
                                "woman standing park coat", "woman formal modest dress", "woman satin blouse",
                                "woman pleated skirt", "woman trench coat street", "woman linen dress long",
                                "woman silk blouse portrait", "woman bridesmaid modest", "woman collared shirt",
                                "woman shawl dress", "woman modest outdoor portrait"]),
    "ui_icons": (300, False, ["app icon flat", "emoji icon", "chat icon badge", "flat vector icon",
                              "round avatar icon", "notification icon", "sticker illustration", "ui button icon",
                              "social media icon", "profile icon symbol", "colorful logo badge", "cute animal sticker",
                              "smiley emoji", "cartoon icon badge", "messenger icon"]),
}

CHILD_BLOCK = re.compile(
    r"child|girl|boy|teen|kid|baby|infant|famil|naturis|nudis|youth|school|minor|adolesc|young|"
    r"son\b|daughter|mother|father|pregnan",
    re.I,
)


def search(q, page, mature):
    kw = dict(q=q, license="by,by-sa,cc0,pdm", page_size=20, page=page,  # category=photograph drops most Flickr hits
              excluded_source="wikimedia")
    if mature:
        kw["mature"] = "true"
    url = API + "?" + urllib.parse.urlencode(kw)
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 30 * (attempt + 1)
                print(f"  rate limited, waiting {wait}s", flush=True)
                time.sleep(wait)
            else:
                return {}
        except Exception:  # noqa: BLE001
            time.sleep(2 ** attempt)
    return {}


def blocked(r, bucket=""):
    text = " ".join([r.get("title") or ""] + [t.get("name", "") for t in r.get("tags") or []])
    pat = CHILD_BLOCK if bucket == "ui_icons" else fc.BLOCK
    return bool(pat.search(text))


def candidates(bucket, n, mature, queries, seen):
    per_q = max(20, n // len(queries) + 10)
    out = []
    for q in queries:
        got = 0
        for page in range(1, 13):
            d = search(q, page, mature)
            res = d.get("results") or []
            for r in res:
                if r["id"] in seen or blocked(r, bucket) or (r.get("width") or 999) < 256 or (r.get("height") or 999) < 256:
                    continue
                if r.get("license") not in ("by", "by-sa", "cc0", "pdm"):
                    continue
                seen.add(r["id"])
                out.append(dict(id=r["id"], bucket=bucket, query=q, title=r.get("title"), license=r["license"],
                                license_version=r.get("license_version"), creator=r.get("creator"),
                                landing=r.get("foreign_landing_url"), url=r["url"], source=r.get("source")))
                got += 1
            time.sleep(1.2)
            if got >= per_q or len(res) < 20 or page >= (d.get("page_count") or 0):
                break
        print(f"  {bucket}: '{q}' -> {got}", flush=True)
    return out[:n]


def download(c):
    from PIL import Image
    p = f"{ROOT}/img/{c['id']}.jpg"
    if not os.path.exists(p):
        try:
            data = urllib.request.urlopen(urllib.request.Request(c["url"], headers=UA), timeout=30).read()
            im = Image.open(io.BytesIO(data)).convert("RGB")
            im.thumbnail((512, 512))
            if min(im.size) < 128:
                return None
            im.save(p, quality=88)
        except Exception:  # noqa: BLE001
            return None
    return dict(c, path=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", default=",".join(BUCKETS))
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(f"{ROOT}/img", exist_ok=True)
    meta_p = f"{ROOT}/meta.jsonl"
    old = [json.loads(l) for l in open(meta_p, encoding="utf-8")] if os.path.exists(meta_p) else []
    seen = {r["id"] for r in old}
    new = []
    for b in a.buckets.split(","):
        n, mature, qs = BUCKETS[b]
        cands = candidates(b, int(n * a.scale), mature, qs, seen)
        with ThreadPoolExecutor(6) as ex:
            got = [r for r in ex.map(download, cands) if r]
        print(f"{b}: {len(cands)} candidates, {len(got)} downloaded", flush=True)
        new += got
    # child gate: strict for nudity (0.05), strict 0.1 for new targeted packs, 0.3 elsewhere
    nude = [r for r in new if r["bucket"] == "nude"]
    strict_b = ("men_skin2", "men_dressed2", "fp_modest2", "ui_icons")
    men2 = [r for r in new if r["bucket"] in strict_b]
    rest = [r for r in new if r["bucket"] not in ("nude",) + strict_b]
    keep = ((fc.child_gate(nude, thr=0.05) if nude else []) + (fc.child_gate(men2, thr=0.1) if men2 else [])
            + (fc.child_gate(rest, thr=0.3) if rest else []))
    with open(meta_p, "a", encoding="utf-8", newline="\n") as f:
        for r in keep:
            f.write(json.dumps({k: v for k, v in r.items() if k != "url"}, ensure_ascii=False) + "\n")
    from collections import Counter
    print("kept", Counter(r["bucket"] for r in keep))


if __name__ == "__main__":
    main()
