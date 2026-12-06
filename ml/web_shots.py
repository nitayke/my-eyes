"""Phone-like screenshots of PUBLIC web pages on the PC (no phone, no personal feed).

Headless Chromium at a phone viewport (412x915 CSS px, DPR 2.625 = 1080x2402 like the Redmi 13)
scrolls each page, takes viewport screenshots, finds photo regions with the Python twin of
PhotoRegions.kt (run on the JVM via apps/android-spike/tools/photo_regions.py) and saves de-duplicated region crops.
The crops look like what the app classifies, so they serve as a realistic labeled test set
(label with label_gemini.py v2, two models) and, from other sites, as extra training data.

    ml/.venv/Scripts/python ml/web_shots.py urls.txt ml/data/web/img --screens 12 [--full ml/data/web/full]
"""
import io
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath("apps/android-spike/tools"))
from photo_regions import find_regions  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_feed_test import ahash  # noqa: E402


def main(url_file, out, screens, full_dir=None):
    from playwright.sync_api import sync_playwright
    urls = [u.strip() for u in open(url_file, encoding="utf-8") if u.strip() and not u.startswith("#")]
    os.makedirs(out, exist_ok=True)
    seen, n = [], 0
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": 412, "height": 915}, device_scale_factor=2.625, is_mobile=True,
                            has_touch=True, locale="he-IL",
                            user_agent="Mozilla/5.0 (Linux; Android 14; Mobile) AppleWebKit/537.36 "
                                       "(KHTML, like Gecko) Chrome/131.0 Mobile Safari/537.36")
        for k, url in enumerate(urls):
            page = ctx.new_page()
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_timeout(2500)
                for s in range(screens):
                    shot = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
                    img = np.asarray(shot)
                    if full_dir:  # whole phone screen, for full-screen training (CLAUDE.md next step 3)
                        os.makedirs(full_dir, exist_ok=True)
                        shot.thumbnail((960, 960))
                        shot.save(os.path.join(full_dir, f"s{k:02d}_{s:02d}.jpg"), quality=85)
                    h, w = img.shape[:2]
                    for (x0, y0, x1, y1) in find_regions(img, (0, 0, w, h)):
                        if min(x1 - x0, y1 - y0) < 200:
                            continue
                        crop = Image.fromarray(img[y0:y1, x0:x1])
                        crop.thumbnail((640, 640))
                        hh = ahash(crop)
                        if any((hh != o).sum() <= 6 for o in seen):
                            continue
                        seen.append(hh)
                        crop.save(os.path.join(out, f"w{k:02d}_{s:02d}_{x0}_{y0}.jpg"), quality=90)
                        n += 1
                    page.mouse.wheel(0, 700)
                    page.wait_for_timeout(1200)
                print(f"{url}: total crops {n}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"{url}: failed {str(e)[:80]}", flush=True)
            page.close()
        b.close()


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[a.index("--screens") + 1]) if "--screens" in a else 12,
         a[a.index("--full") + 1] if "--full" in a else None)
