"""Real web test screens for the photo KINDS the cell map must never miss (9 Dec 2026): round photos, person
cut-outs / stickers (transparent PNGs, no frame), models on white, tiny-gutter grids, clipped / shaped photos.

TEST ONLY: never trained on. Labels come from the DOM (same capture as ml/region_bench.py: visible <img>/<video>
rects at a phone viewport), so no labeler is needed. Per photo the DOM also tells its kind:
  circle    border-radius >= 45% of the short side (on the image or a clipping ancestor)
  rounded   border-radius >= 8 CSS px            shaped   clip-path / mask on the image or an ancestor
  rotated   a rotate() transform                 png      the source is a .png / .webp / .gif (often a cut-out)
Pixel kinds (frameless, white_bg, dark, size, cut) come from ml/cellmap_types.py at eval time.

Visibility check (9 Dec 2026): DOM occlusion tests miss cookie dialogs drawn in transparent shadow hosts / iframes
(SoundCloud, HELLO!) and "Access Denied" pages, so after each screenshot every <img>/<video> is hidden and a
second screenshot taken: a rect counts only if >= 30% of its pixels change (the image is really on screen).

Domains of any TRAIN list (web2 part of region_bench.URLS, web_urls_train*/ext*) are refused, so these pages are
new to every model.

    ml/.venv/Scripts/python ml/region_bench_kinds.py collect ml/data/region_bench_kinds [--screens 3]
    ml/.venv/Scripts/python ml/region_bench_kinds.py stats ml/data/region_bench_kinds
"""
import argparse
import collections
import glob
import io
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))

URLS = [
    # round photos: cast / speaker / author / artist rows, round category rows in shops, stories
    "https://m.imdb.com/title/tt0111161/", "https://m.imdb.com/title/tt0068646/", "https://m.imdb.com/title/tt1375666/",
    "https://www.goodreads.com/choiceawards/best-books-2024", "https://www.ted.com/speakers",
    "https://about.gitlab.com/company/team/", "https://www.bhol.co.il/", "https://www.jdn.co.il/",
    "https://www.kipa.co.il/", "https://www.hm-news.co.il/", "https://www.93fm.co.il/",
    "https://www.zalando.co.uk/womens-clothing-dresses/", "https://www.zalando.co.uk/mens-clothing-shirts/",
    "https://shop.mango.com/gb/en/c/women/dresses_b4864b2e", "https://www.pullandbear.com/il/en/",
    "https://www.newlook.com/uk/womens/clothing/dresses/c/uk-womens-clothing-dresses",
    "https://www.prettylittlething.com/clothing/dresses.html", "https://www.riverisland.com/c/women/dresses",
    "https://www.fashionnova.com/collections/dresses", "https://www.factory54.co.il/",
    "https://www.adikastyle.com/", "https://www.macys.com/shop/womens-clothing/dresses?id=5449",
    "https://www.kohls.com/catalog/womens-dresses-clothing.jsp?CN=Gender:Womens+Product:Dresses+Department:Clothing",
    # cut-outs / stickers on plain backgrounds (transparent PNG people, sticker shops and packs)
    "https://pngimg.com/images/people/woman", "https://pngimg.com/images/people/man",
    "https://pngimg.com/images/people/girl", "https://www.stickpng.com/cat/celebrities",
    "https://www.pngwing.com/en/search?q=woman", "https://www.pngegg.com/en/search?q=model",
    "https://www.redbubble.com/shop/stickers", "https://getstickerpack.com/stickers",
    "https://www.stickermule.com/marketplace", "https://www.teepublic.com/stickers",
    # models on white / light grey, tight grids
    "https://www.zara.com/il/en/woman-dresses-l1066.html", "https://www2.hm.com/he_il/women.html",
    "https://www.bershka.com/il/en/", "https://www.stradivarius.com/il/en/",
    "https://www.asos.com/men/", "https://www.uniqlo.com/uk/en/women",
    # people in shaped / clipped frames, editorial layouts, dark pages
    "https://www.billboard.com/", "https://www.vanityfair.com/", "https://www.harpersbazaar.com/",
    "https://www.esquire.com/", "https://www.cosmopolitan.com/", "https://www.teenvogue.com/",
    "https://www.espn.com/", "https://www.nba.com/", "https://www.fifa.com/en",
    "https://www.netflix.com/il-en/", "https://www.disneyplus.com/", "https://www.hulu.com/welcome",
    # more round people photos
    "https://www.last.fm/music", "https://www.last.fm/tag/pop/artists", "https://soundcloud.com/discover",
    "https://www.deezer.com/en/channels/explore", "https://www.patreon.com/explore",
    "https://www.themoviedb.org/movie/550-fight-club", "https://www.themoviedb.org/person",
    "https://www.tvguide.com/movies/the-shawshank-redemption/cast/2000108459/",
    "https://www.kikar.co.il/", "https://www.mako.co.il/news", "https://www.walla.co.il/",
]

JS_KINDS = r"""
() => {
  const vw = innerWidth, vh = innerHeight, out = [];
  const transparent = c => !c || c === 'transparent' || /rgba\(.*,\s*0\)$/.test(c);
  const px = v => parseFloat(v) || 0;
  for (const el of document.querySelectorAll('img, video')) {
    if (el.tagName === 'IMG' && !(el.complete && el.naturalWidth > 0)) continue;
    if (el.tagName === 'VIDEO' && el.readyState < 2 && !el.poster) continue;
    let r = el.getBoundingClientRect();
    let x0 = Math.max(0, r.left), y0 = Math.max(0, r.top), x1 = Math.min(vw, r.right), y1 = Math.min(vh, r.bottom);
    let ok = true, radius = 0, shaped = false, rotated = false;
    for (let a = el; a && a !== document.documentElement; a = a.parentElement) {
      const cs = getComputedStyle(a);
      if (cs.visibility === 'hidden' || cs.display === 'none' || parseFloat(cs.opacity) < 0.3) { ok = false; break; }
      const ar = a.getBoundingClientRect();
      const near = Math.abs(ar.width - r.width) < 0.3 * r.width + 4 && Math.abs(ar.height - r.height) < 0.3 * r.height + 4;
      if (near) {
        const rr = Math.max(px(cs.borderTopLeftRadius), px(cs.borderTopRightRadius), px(cs.borderBottomLeftRadius));
        if (cs.borderTopLeftRadius.endsWith('%')) radius = Math.max(radius, px(cs.borderTopLeftRadius) / 100 * Math.min(ar.width, ar.height));
        else radius = Math.max(radius, rr);
        if ((cs.clipPath && cs.clipPath !== 'none') || (cs.maskImage && cs.maskImage !== 'none')) shaped = true;
      }
      if (cs.transform && cs.transform.startsWith('matrix(')) {
        const m = cs.transform.slice(7, -1).split(',').map(parseFloat);
        if (Math.abs(m[1]) > 0.02) rotated = true;
      }
      if (a !== el && a !== document.body && (cs.overflowX !== 'visible' || cs.overflowY !== 'visible')) {
        if (ar.width < 2 || ar.height < 2) continue;
        if (cs.overflowX !== 'visible') { x0 = Math.max(x0, ar.left); x1 = Math.min(x1, ar.right); }
        if (cs.overflowY !== 'visible') { y0 = Math.max(y0, ar.top); y1 = Math.min(y1, ar.bottom); }
      }
    }
    if (!ok || x1 - x0 < 20 || y1 - y0 < 20) continue;
    let vis = 0;
    for (const fy of [0.15, 0.5, 0.85]) for (const fx of [0.15, 0.5, 0.85]) {
      const h = document.elementFromPoint(x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy);
      if (!h) continue;
      if (h === el || h.contains(el) || el.contains(h)) { vis++; continue; }
      if (h.tagName !== 'IMG' && h.tagName !== 'VIDEO' && transparent(getComputedStyle(h).backgroundColor)
          && !getComputedStyle(h).backgroundImage.includes('url')) vis++;
    }
    if (vis < 7) continue;
    const src = (el.currentSrc || el.src || el.poster || '').split('?')[0].toLowerCase();
    const kinds = [];
    const short = Math.min(r.width, r.height);
    if (radius >= 0.45 * short) kinds.push('circle'); else if (radius >= 8) kinds.push('rounded');
    if (shaped) kinds.push('shaped');
    if (rotated) kinds.push('rotated');
    if (/\.(png|webp|gif)$/.test(src)) kinds.push('png');
    out.push([x0, y0, x1, y1, kinds]);
  }
  return out;
}
"""


JS_HIDE = """() => { for (const el of document.querySelectorAll('img, video')) {
  el.dataset.vis = el.style.visibility; el.style.visibility = 'hidden'; } }"""
JS_SHOW = """() => { for (const el of document.querySelectorAll('img, video')) {
  el.style.visibility = el.dataset.vis || ''; } }"""


def _domain(u):
    d = re.sub(r"^https?://", "", u).split("/")[0].lower()
    parts = d.split(".")
    return ".".join(parts[-3:]) if parts[-2] in ("co", "com", "org") and len(parts) > 2 else ".".join(parts[-2:])


def used_domains():
    """Domains of every TRAIN list: web2 (the region_bench.URLS part from the "web2 additions" on, the cell
    map's training web set) and web_urls_train* / ext*. Domains only in test lists are allowed (no leak)."""
    import region_bench
    urls = list(region_bench.URLS[region_bench.URLS.index("https://www.ign.com/"):])
    for f in glob.glob("ml/web_urls_train*.txt") + glob.glob("ml/web_urls_ext*.txt"):
        urls += [l.strip() for l in open(f, encoding="utf8") if l.strip().startswith("http")]
    return {_domain(u) for u in urls}


def collect(out, screens):
    from playwright.sync_api import sync_playwright
    used = used_domains()
    urls = [u for u in URLS if _domain(u) not in used]
    skipped = [u for u in URLS if _domain(u) in used]
    if skipped:
        print("skipped (domain already in another list):", skipped, flush=True)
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
        for k, url in enumerate(urls):
            if url in done:
                continue
            page = ctx.new_page()
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_timeout(3500)
                for s in range(screens):
                    page.mouse.wheel(0, 700 if s else 0)
                    page.wait_for_timeout(1500)
                    png = page.screenshot()
                    rects = page.evaluate(JS_KINDS)
                    shot = Image.open(io.BytesIO(png)).convert("RGB")
                    page.evaluate(JS_HIDE)
                    page.wait_for_timeout(300)
                    bare = np.asarray(Image.open(io.BytesIO(page.screenshot())).convert("RGB"), np.int16)
                    page.evaluate(JS_SHOW)
                    diff = np.abs(np.asarray(shot, np.int16) - bare).max(2) > 24
                    sc = shot.width / 412
                    gt, kinds = [], []
                    for x0, y0, x1, y1, kd in rects:
                        r = [round(x0 * sc), round(y0 * sc), round(x1 * sc), round(y1 * sc)]
                        r = [max(0, r[0]), max(0, r[1]), min(shot.width, r[2]), min(shot.height, r[3])]
                        if r[2] - r[0] < 128 or r[3] - r[1] < 128 or r in gt:
                            continue
                        if diff[r[1]:r[3], r[0]:r[2]].mean() < 0.3:  # not really on screen
                            continue
                        if True:
                            gt.append(r)
                            kinds.append(kd)
                    name = f"k{k:02d}_{s:02d}.webp"
                    shot.save(os.path.join(out, name), lossless=True, quality=50, method=4)
                    meta.write(json.dumps({"url": url, "file": name, "photos": gt, "kinds": kinds}) + "\n")
                    meta.flush()
                print(f"{url}: ok", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"{url}: failed {str(e)[:80]}", flush=True)
            page.close()
        b.close()


def stats(root):
    c = collections.Counter()
    screens = 0
    for l in open(f"{root}/rects.jsonl", encoding="utf8"):
        r = json.loads(l)
        screens += 1
        c["photos"] += len(r["photos"])
        for kd in r["kinds"]:
            c.update(kd)
    print("screens", screens, dict(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "stats"])
    ap.add_argument("out")
    ap.add_argument("--screens", type=int, default=3)
    a = ap.parse_args()
    collect(a.out, a.screens) if a.cmd == "collect" else stats(a.out)


if __name__ == "__main__":
    main()
