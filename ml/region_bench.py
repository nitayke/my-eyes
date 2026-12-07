"""Ground-truth benchmark for photo-region detection (PhotoRegions.kt, run on the JVM via tools/photo_regions.py).

Public pages only (web_urls_train*.txt, never the test lists), no personal data. Headless Chromium at
the phone viewport of web_shots.py takes viewport screenshots and, at the same moment, records the
visible rects of <img>/<video> elements from the DOM (clipped to the viewport and to overflow-clipping
ancestors, mostly unoccluded, >= 128 screen px both sides). Those rects are the "true photos".

    ml/.venv/Scripts/python ml/region_bench.py collect ml/data/region_bench --screens 5
    ml/.venv/Scripts/python ml/region_bench.py eval ml/data/region_bench [--draw out_dir]

Metrics (eval), per true photo: best IoU with one detected region (>= 0.7 = "good"), area covered by
the union of regions (recall proxy: splitting must never lower it), "merged" (the region that covers
most of it also covers >= 50% of another true photo), "split" (>= 2 regions each hold >= 15% of it),
and find_regions latency (Python, relative only; phone timings come from logcat).
"""
import io
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath("apps/android-spike/tools"))
from photo_regions import find_regions  # noqa: E402

MIN_SIDE = 128  # screen px, same as MIN_CELLS_W * CELL * SAMPLE

URLS = [  # grid-heavy pages (thin gutters) plus news/shops, all from web_urls_train*.txt
    # (unsplash.com shows a bot check to headless Chromium: not used, never bypassed)
    "https://www.pexels.com/search/beach/", "https://www.pexels.com/search/woman/",
    "https://www.pexels.com/search/summer/", "https://www.pexels.com/search/men/",
    "https://commons.m.wikimedia.org/wiki/Category:Beaches_in_Israel",
    "https://commons.m.wikimedia.org/wiki/Category:Fitness",
    "https://commons.m.wikimedia.org/wiki/Category:Dancers",
    "https://commons.m.wikimedia.org/wiki/Category:Women_wearing_dresses",
    "https://commons.m.wikimedia.org/wiki/Category:Street_photography",
    "https://commons.m.wikimedia.org/wiki/Category:Fashion_models",
    "https://commons.m.wikimedia.org/wiki/Category:Israeli_women",
    "https://www2.hm.com/en_gb/ladies/shop-by-product/swimwear.html",
    "https://www2.hm.com/en_gb/ladies/shop-by-product/dresses.html",
    "https://www2.hm.com/en_gb/men/shop-by-product/t-shirts-and-tank-tops.html",
    "https://www.asos.com/women/dresses/cat/?cid=8799",
    "https://www.asos.com/men/t-shirts-vests/cat/?cid=7616",
    "https://www.next.co.il/he", "https://www.terminalx.com/", "https://www.castro.com/women",
    "https://www.fox.co.il/women", "https://www.renuar.co.il/", "https://www.gymshark.com/",
    "https://www.uniqlo.com/us/en/women", "https://www.lululemon.com/",
    "https://www.ynet.co.il/", "https://www.ynet.co.il/laisha", "https://www.mako.co.il/",
    "https://www.mako.co.il/women-fashion", "https://www.walla.co.il/celebs",
    "https://www.maariv.co.il/", "https://www.israelhayom.co.il/", "https://www.sport5.co.il/",
    "https://www.kikar.co.il/", "https://www.bbc.com/sport", "https://people.com/",
    "https://www.dailymail.co.uk/femail/index.html", "https://www.vogue.com/fashion",
    "https://www.elle.com/fashion/", "https://www.gq.com/style", "https://www.allrecipes.com/",
    "https://www.ikea.com/il/he/", "https://www.yad2.co.il/", "https://www.archdaily.com/",
    "https://en.m.wikipedia.org/wiki/Surfing", "https://en.m.wikipedia.org/wiki/Tel_Aviv",
    "https://www.imdb.com/chart/starmeter/", "https://www.buzzfeed.com/", "https://www.theverge.com/",
    "https://www.pexels.com/search/gym/", "https://www.pexels.com/search/fitness/",
    "https://www.pexels.com/search/selfie/", "https://www.pexels.com/search/swimwear/",
    "https://www.pexels.com/search/food/",
    "https://commons.m.wikimedia.org/wiki/Category:Swimming_pools",
    "https://commons.m.wikimedia.org/wiki/Category:Ballet",
    "https://commons.m.wikimedia.org/wiki/Category:Music_festivals",
    "https://commons.m.wikimedia.org/wiki/Category:Women_wearing_shorts",
    "https://commons.m.wikimedia.org/wiki/Category:Women_wearing_tank_tops",
    "https://commons.m.wikimedia.org/wiki/Category:Men_wearing_shorts",
    "https://commons.m.wikimedia.org/wiki/Category:Tennis_players",
    "https://commons.m.wikimedia.org/wiki/Category:Orthodox_Jewish_women",
    "https://commons.m.wikimedia.org/wiki/Category:Markets",
    "https://commons.m.wikimedia.org/wiki/Category:Beaches_of_Eilat",
    "https://commons.m.wikimedia.org/wiki/Category:Cosplay",
    "https://commons.m.wikimedia.org/wiki/Category:Haredim",
    "https://en.m.wikipedia.org/wiki/Gal_Gadot", "https://en.m.wikipedia.org/wiki/Bodybuilding",
    "https://en.m.wikipedia.org/wiki/Gymnastics", "https://en.m.wikipedia.org/wiki/Miss_Israel",
    "https://www.walla.co.il/fashion", "https://www.onlife.co.il/", "https://www.xnet.co.il/",
    "https://www.lady-globes.co.il/", "https://www.timeout.co.il/", "https://www.foxnews.com/lifestyle",
    "https://www.huffpost.com/life", "https://www.independent.co.uk/life-style/fashion",
    "https://www.hellomagazine.com/fashion/", "https://www.shein.com/", "https://www.boohoo.com/",
    "https://www.gap.com/", "https://www.golfco.co.il/", "https://www.shilav.co.il/",
    "https://www.super-pharm.co.il/", "https://www.tasteofhome.com/", "https://www.dezeen.com/",
    # --- web2 additions: dark-themed, tech, gaming, music, film, art, space ---
    "https://www.ign.com/", "https://www.gamespot.com/", "https://www.pcgamer.com/",
    "https://www.polygon.com/", "https://kotaku.com/", "https://www.rockpapershotgun.com/",
    "https://www.eurogamer.net/", "https://www.imdb.com/chart/top/", "https://www.imdb.com/chart/moviemeter/",
    "https://letterboxd.com/films/popular/", "https://www.rottentomatoes.com/", "https://pitchfork.com/",
    "https://bandcamp.com/discover", "https://www.nme.com/", "https://www.rollingstone.com/music/",
    "https://www.stereogum.com/", "https://www.engadget.com/", "https://www.wired.com/",
    "https://arstechnica.com/", "https://www.gsmarena.com/", "https://www.cnet.com/",
    "https://www.techradar.com/", "https://www.behance.net/galleries", "https://dribbble.com/shots/popular",
    "https://www.artstation.com/", "https://www.deviantart.com/", "https://www.nasa.gov/image-of-the-day/",
    "https://www.nasa.gov/gallery/", "https://www.nationalgeographic.com/photography",
    "https://www.spacex.com/", "https://www.flickr.com/explore", "https://500px.com/popular",
    # --- web2 additions: Hebrew news, recipes, travel, tech, shopping, Wikipedia ---
    "https://www.mako.co.il/food-recipes", "https://13tv.co.il/", "https://www.kan.org.il/",
    "https://www.calcalist.co.il/", "https://www.themarker.com/", "https://www.globes.co.il/",
    "https://www.haaretz.co.il/", "https://www.lametayel.co.il/", "https://www.zap.co.il/",
    "https://ksp.co.il/web/", "https://www.ivory.co.il/", "https://www.bug.co.il/",
    "https://www.ace.co.il/", "https://www.homecenter.co.il/", "https://www.shufersal.co.il/online/he/",
    "https://www.geektime.co.il/", "https://www.tgspot.co.il/", "https://www.foodsdictionary.co.il/",
    "https://www.hashulchan.co.il/", "https://www.10dakot.co.il/", "https://www.nikib.co.il/",
    "https://www.tiuli.com/", "https://www.one.co.il/", "https://www.ice.co.il/",
    "https://www.bizportal.co.il/",
    "https://he.m.wikipedia.org/wiki/%D7%99%D7%A8%D7%95%D7%A9%D7%9C%D7%99%D7%9D",
    "https://he.m.wikipedia.org/wiki/%D7%99%D7%A9%D7%A8%D7%90%D7%9C",
    "https://he.m.wikipedia.org/wiki/%D7%97%D7%99%D7%A4%D7%94",
    # --- web2 additions: English recipes, travel, news, design, shops ---
    "https://www.bbcgoodfood.com/recipes", "https://www.seriouseats.com/", "https://www.bonappetit.com/",
    "https://www.epicurious.com/", "https://www.simplyrecipes.com/", "https://www.lonelyplanet.com/",
    "https://www.atlasobscura.com/", "https://www.cntraveler.com/", "https://www.bbc.com/news",
    "https://www.theguardian.com/international", "https://www.npr.org/", "https://apnews.com/",
    "https://www.reuters.com/pictures/", "https://www.smithsonianmag.com/",
    "https://www.thisiscolossal.com/", "https://www.boredpanda.com/", "https://www.designboom.com/",
    "https://www.wallpaper.com/", "https://www.etsy.com/c/home-and-living", "https://www.wayfair.com/",
    "https://www.target.com/", "https://www.bestbuy.com/",
    # --- web2 additions: Wikimedia Commons categories & English Wikipedia ---
    "https://commons.m.wikimedia.org/wiki/Category:Night_photography",
    "https://commons.m.wikimedia.org/wiki/Category:Concerts",
    "https://commons.m.wikimedia.org/wiki/Category:Astronomy",
    "https://commons.m.wikimedia.org/wiki/Category:Fireworks",
    "https://commons.m.wikimedia.org/wiki/Category:Architecture",
    "https://commons.m.wikimedia.org/wiki/Category:Landscapes",
    "https://commons.m.wikimedia.org/wiki/Category:Wildlife",
    "https://commons.m.wikimedia.org/wiki/Category:Portraits",
    "https://commons.m.wikimedia.org/wiki/Category:Cities_at_night",
    "https://commons.m.wikimedia.org/wiki/Category:Cooking",
    "https://en.m.wikipedia.org/wiki/Jerusalem", "https://en.m.wikipedia.org/wiki/Tokyo",
    "https://en.m.wikipedia.org/wiki/Photography",
    "https://en.m.wikipedia.org/wiki/Cinema_of_the_United_States",
    "https://en.m.wikipedia.org/wiki/Space_exploration",
    # --- web2 batch 2: extra dark-themed, Hebrew, recipes, travel, culture ---
    "https://www.theverge.com/tech", "https://www.ign.com/reviews",
    "https://www.gamespot.com/games/reviews/", "https://www.eurogamer.net/reviews",
    "https://www.nme.com/reviews", "https://pitchfork.com/reviews/albums/",
    "https://www.gsmarena.com/reviews.php3", "https://www.behance.net/galleries/photography",
    "https://dribbble.com/shots/popular/illustration", "https://www.deviantart.com/tag/digitalart",
    "https://www.deviantart.com/tag/photography", "https://www.nasa.gov/missions/",
    "https://hubblesite.org/images/gallery", "https://webbtelescope.org/images",
    "https://www.calcalist.co.il/calcalistech", "https://www.globes.co.il/news/home.aspx?fid=594",
    "https://www.haaretz.co.il/gallery", "https://13tv.co.il/news/", "https://www.ice.co.il/media",
    "https://he.m.wikipedia.org/wiki/%D7%AA%D7%9C_%D7%90%D7%91%D7%99%D7%91-%D7%99%D7%A4%D7%95",
    "https://he.m.wikipedia.org/wiki/%D7%90%D7%99%D7%9C%D7%AA",
    "https://he.m.wikipedia.org/wiki/%D7%94%D7%9B%D7%A0%D7%A8%D7%AA",
    "https://www.seriouseats.com/recipes-by-course-5117906", "https://www.bonappetit.com/recipes",
    "https://www.bbc.com/culture", "https://www.bbc.com/travel",
    "https://www.smithsonianmag.com/category/science-nature/",
    "https://www.thisiscolossal.com/category/photography/",
    "https://en.m.wikipedia.org/wiki/Paris", "https://en.m.wikipedia.org/wiki/New_York_City",
]

# Visible photo rects in CSS px (viewport coords), clipped to the viewport and clipping ancestors.
JS_RECTS = r"""
() => {
  const vw = innerWidth, vh = innerHeight, out = [];
  const transparent = c => !c || c === 'transparent' || /rgba\(.*,\s*0\)$/.test(c);
  for (const el of document.querySelectorAll('img, video')) {
    if (el.tagName === 'IMG' && !(el.complete && el.naturalWidth > 0)) continue;
    if (el.tagName === 'VIDEO' && el.readyState < 2 && !el.poster) continue;
    let r = el.getBoundingClientRect();
    let x0 = Math.max(0, r.left), y0 = Math.max(0, r.top), x1 = Math.min(vw, r.right), y1 = Math.min(vh, r.bottom);
    let ok = true;
    for (let a = el; a && a !== document.documentElement; a = a.parentElement) {
      const cs = getComputedStyle(a);
      if (cs.visibility === 'hidden' || cs.display === 'none' || parseFloat(cs.opacity) < 0.3) { ok = false; break; }
      // body/html overflow clips to the viewport (already applied), not to their own box
      if (a !== el && a !== document.body && (cs.overflowX !== 'visible' || cs.overflowY !== 'visible')) {
        const ar = a.getBoundingClientRect();
        // a zero-size clipping box does not clip absolutely positioned content (Pexels grid)
        if (ar.width < 2 || ar.height < 2) continue;
        if (cs.overflowX !== 'visible') { x0 = Math.max(x0, ar.left); x1 = Math.min(x1, ar.right); }
        if (cs.overflowY !== 'visible') { y0 = Math.max(y0, ar.top); y1 = Math.min(y1, ar.bottom); }
      }
    }
    if (!ok || x1 - x0 < 20 || y1 - y0 < 20) continue;
    // Occlusion: 3x3 grid of points; a hit counts if it is the element, an ancestor of it, or a
    // transparent overlay (link layers on cards). Opaque headers/popups count as occluders.
    let vis = 0;
    for (const fy of [0.15, 0.5, 0.85]) for (const fx of [0.15, 0.5, 0.85]) {
      const h = document.elementFromPoint(x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy);
      if (!h) continue;
      if (h === el || h.contains(el) || el.contains(h)) { vis++; continue; }
      if (h.tagName !== 'IMG' && h.tagName !== 'VIDEO' && transparent(getComputedStyle(h).backgroundColor)
          && !getComputedStyle(h).backgroundImage.includes('url')) vis++;
    }
    if (vis < 7) continue;
    out.push([x0, y0, x1, y1]);
  }
  return out;
}
"""


def collect(out, screens):
    from playwright.sync_api import sync_playwright
    os.makedirs(out, exist_ok=True)
    meta_path = os.path.join(out, "rects.jsonl")
    done = set()
    if os.path.exists(meta_path):
        done = {json.loads(l)["url"] for l in open(meta_path, encoding="utf-8")}
    meta = open(meta_path, "a", encoding="utf-8", newline="\n")
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": 412, "height": 915}, device_scale_factor=2.625, is_mobile=True,
                            has_touch=True, locale="he-IL",
                            user_agent="Mozilla/5.0 (Linux; Android 14; Mobile) AppleWebKit/537.36 "
                                       "(KHTML, like Gecko) Chrome/131.0 Mobile Safari/537.36")
        for k, url in enumerate(URLS):
            if url in done:
                continue
            page = ctx.new_page()
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_timeout(3000)
                for s in range(screens):
                    page.mouse.wheel(0, 600 if s else 0)
                    page.wait_for_timeout(1500)
                    png = page.screenshot()
                    rects = page.evaluate(JS_RECTS)
                    shot = Image.open(io.BytesIO(png)).convert("RGB")
                    sc = shot.width / 412
                    gt = []
                    for x0, y0, x1, y1 in rects:
                        r = [round(x0 * sc), round(y0 * sc), round(x1 * sc), round(y1 * sc)]
                        r = [max(0, r[0]), max(0, r[1]), min(shot.width, r[2]), min(shot.height, r[3])]
                        if r[2] - r[0] >= MIN_SIDE and r[3] - r[1] >= MIN_SIDE and r not in gt:
                            gt.append(r)
                    name = f"b{k:02d}_{s:02d}.webp"
                    shot.save(os.path.join(out, name), lossless=True, quality=50, method=4)
                    meta.write(json.dumps({"url": url, "file": name, "photos": gt}) + "\n")
                    meta.flush()
                print(f"{url}: ok", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"{url}: failed {str(e)[:80]}", flush=True)
            page.close()
        b.close()


def _area(r):
    return max(0, r[2] - r[0]) * max(0, r[3] - r[1])


def _inter(a, b):
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _dedupe(photos):
    """Drops a photo nearly contained in a larger one (nested <img>, hover images, zoom layers)."""
    photos = sorted(photos, key=_area, reverse=True)
    keep = []
    for p in photos:
        if all(_inter(p, q) < 0.8 * _area(p) for q in keep):
            keep.append(p)
    return keep


SHOPS = ("castro", "renuar", "gymshark", "gap.com", "ikea", "shilav", "terminalx", "next.co.il", "asos", "hm.com",
         "uniqlo", "boohoo", "shein", "golfco", "super-pharm", "fox.co.il")


def group_of(row):
    """Layout group for the per-layout breakdown."""
    if row.get("layout"):
        return "syn_" + row["layout"].removesuffix("_dark").rstrip("0123456789") + ("_dark" if "dark" in row["layout"] else "")
    u = row["url"]
    if u.startswith("app:"):  # phone app screens (tools/build/app_bench, labelled by hand or from the UI tree)
        return "app_" + u[4:]
    if "commons." in u or "pexels." in u:
        return "web_gallery"
    if "wikipedia." in u:
        return "web_article"
    if any(k in u for k in SHOPS):
        return "web_shop"
    return "web_news"


def load_rows(root):
    rows = [json.loads(l) for f in ("rects.jsonl", "synth.jsonl") if os.path.exists(os.path.join(root, f))
            for l in open(os.path.join(root, f), encoding="utf-8")]
    # Sites with no DOM photo on any screen were blocked (bot checks) or draw photos as CSS backgrounds:
    # no ground truth, so they are left out.
    has = {r["url"] for r in rows if r["photos"]}
    return [r for r in rows if r["url"] in has]


def photographic(img, p) -> bool:
    """Ground truth keeps only photo-like images: pictograms, logos and flat graphics (few colours) are
    <img> too but are not what the detector should find."""
    a = img[p[1]:p[3]:6, p[0]:p[2]:6].reshape(-1, 3) >> 5
    return len(np.unique(a[:, 0] * 64 + a[:, 1] * 8 + a[:, 2])) >= 40


def content_blocks(img, p):
    """8 px blocks of photo p that hold visible content (luma range > 8): flat padding bands and plain studio
    backgrounds are not content, so leaving them uncovered costs nothing (recall is about content)."""
    a = img[p[1]:p[3], p[0]:p[2]].astype(np.int16)
    luma = (a[..., 0] * 299 + a[..., 1] * 587 + a[..., 2] * 114) // 1000
    h, w = (luma.shape[0] + 7) // 8, (luma.shape[1] + 7) // 8
    pad = np.pad(luma, ((0, h * 8 - luma.shape[0]), (0, w * 8 - luma.shape[1])), mode="edge")
    b = pad.reshape(h, 8, w, 8)
    return (b.max(axis=(1, 3)) - b.min(axis=(1, 3))) > 8


def score_screen(photos, regs, img=None):
    """Per-photo records for one screen: iou, cov (area covered by the union of regions), ccov (content blocks
    covered, needs img), merged, split."""
    out = []
    for p in photos:
        pa = _area(p)
        best = max([_inter(r, p) / (_area(r) + pa - _inter(r, p)) for r in regs] or [0])
        m = np.zeros(((p[3] - p[1] + 7) // 8, (p[2] - p[0] + 7) // 8), bool)   # rasterized at 8 px
        for r in regs:
            a0, b0 = max(0, (r[0] - p[0]) // 8), max(0, (r[1] - p[1]) // 8)
            a1, b1 = max(0, -(-(r[2] - p[0]) // 8)), max(0, -(-(r[3] - p[1]) // 8))
            m[b0:b1, a0:a1] = True
        merged = False
        if regs:
            main = max(regs, key=lambda r: _inter(r, p))
            merged = _inter(main, p) >= 0.5 * pa and any(
                q is not p and _inter(main, q) >= 0.5 * _area(q) for q in photos)
        cov = float(m.mean()) if m.size else 0.0
        ccov = cov
        if img is not None and m.size:
            c = content_blocks(img, p)[:m.shape[0], :m.shape[1]]
            ccov = float(m[c].mean()) if c.any() else 1.0
        out.append({"photo": p, "iou": best, "cov": cov, "ccov": ccov, "merged": merged,
                    "split": sum(_inter(r, p) >= 0.15 * pa for r in regs) >= 2})
    return out


def aggregate(recs, screens):
    n = max(1, len(recs))
    regs = sum(s["regions"] for s in screens)
    t = np.array([s["ms"] for s in screens] or [0])
    return {"screens": len(screens), "photos": len(recs), "regions_per_screen": regs / max(1, len(screens)),
            "iou>=0.7": sum(r["iou"] >= 0.7 for r in recs) / n, "iou>=0.5": sum(r["iou"] >= 0.5 for r in recs) / n,
            "merged": sum(r["merged"] for r in recs) / n, "split": sum(r["split"] for r in recs) / n,
            "area_covered": sum(r["cov"] for r in recs) / n, "missed(<50%)": sum(r["cov"] < 0.5 for r in recs) / n,
            "content_covered": sum(r["ccov"] for r in recs) / n, "content_miss": sum(r["ccov"] < 0.9 for r in recs) / n,
            "extra_area": float(np.mean([s["extra"] for s in screens] or [0])),
            "ms_mean": float(t.mean()), "ms_p95": float(np.percentile(t, 95))}


def extra_area(photos, regs, h, w):
    """Share of the screen inside detected regions but outside every true photo (text, reactions, UI
    covered as if it were a photo). Lower is better; splitting or trimming never raises it."""
    m = np.zeros((h // 8 + 1, w // 8 + 1), np.int8)
    for r in regs:
        m[r[1] // 8:(r[3] + 7) // 8, r[0] // 8:(r[2] + 7) // 8] = 1
    for p in photos:
        m[p[1] // 8:(p[3] + 7) // 8, p[0] // 8:(p[2] + 7) // 8] = 0
    return float(m.sum()) / ((h // 8 + 1) * (w // 8 + 1))


def run(root, finder, draw_dir=None):
    """Runs a finder on every screen. Returns (per-photo records, per-screen records)."""
    recs, screens = [], []
    for row in load_rows(root):
        img = np.asarray(Image.open(os.path.join(root, row["file"])).convert("RGB"))
        photos = [p for p in _dedupe(row["photos"]) if photographic(img, p)]
        h, w = img.shape[:2]
        t = time.perf_counter()
        regs = finder(img, (0, 0, w, h))
        ms = (time.perf_counter() - t) * 1000
        g = group_of(row)
        sr = score_screen(photos, regs, img)
        for r in sr:
            r.update(file=row["file"], group=g)
        recs += sr
        screens.append({"file": row["file"], "group": g, "regions": len(regs), "ms": ms, "regs": regs,
                        "extra": extra_area(photos, regs, h, w)})
        if draw_dir:
            from PIL import ImageDraw
            os.makedirs(draw_dir, exist_ok=True)
            im = Image.fromarray(img)
            d = ImageDraw.Draw(im)
            for p in photos:
                d.rectangle(p, outline=(0, 90, 255), width=4)
            for r in regs:
                d.rectangle(r, outline=(0, 200, 0), width=8)
            im.thumbnail((540, 1200))
            im.save(os.path.join(draw_dir, row["file"].replace(".webp", ".jpg")), quality=80)
    return recs, screens


def evaluate(root, draw_dir=None, finder=find_regions, by_group=False):
    recs, screens = run(root, finder, draw_dir)
    res = {"all": aggregate(recs, screens)}
    if by_group:
        for g in sorted({s["group"] for s in screens}):
            res[g] = aggregate([r for r in recs if r["group"] == g], [s for s in screens if s["group"] == g])
    return res if by_group else res["all"]


def main():
    a = sys.argv
    if a[1] == "collect":
        collect(a[2], int(a[a.index("--screens") + 1]) if "--screens" in a else 5)
    else:
        res = evaluate(a[2], a[a.index("--draw") + 1] if "--draw" in a else None, by_group=True)
        keys = list(res["all"])
        print(f"{'group':16s}" + "".join(f"{k[:11]:>12s}" for k in keys))
        for g, m in res.items():
            print(f"{g:16s}" + "".join(f"{m[k]:12.3f}" if isinstance(m[k], float) else f"{m[k]:12d}" for k in keys))


if __name__ == "__main__":
    main()
