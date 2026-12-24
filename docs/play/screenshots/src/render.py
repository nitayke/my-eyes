"""Render the Google Play pictures: src/shots.html -> docs/play/screenshots/<id>.png (1080x1920, no alpha).

  ml/.venv/Scripts/python docs/play/screenshots/src/render.py
The words of the app's own screens come from strings.xml, so run it again when they change.
"""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
RES = HERE.parents[3] / "apps/android-spike/app/src/main/res"


def main() -> None:
    strings = {e.get("name"): (e.text or "").replace('\\"', '"').replace("\\'", "'") for e in ET.parse(RES / "values/strings.xml").iter("string")}
    html = (HERE / "shots.html").read_text(encoding="utf-8")
    html = re.sub(r"\{\{s:(\w+)\}\}", lambda m: strings[m[1]], html)
    eye = re.search(r'pathData="([^"]+)"', (RES / "drawable/ic_eye.xml").read_text(encoding="utf-8"))[1]
    for k, v in ("font", (RES / "font").as_uri()), ("lens", (RES / "drawable-nodpi/hero_lens_active.png").as_uri()), ("eye", eye):
        html = html.replace("{{%s}}" % k, v)
    page_file = HERE / "_filled.html"
    page_file.write_text(html, encoding="utf-8", newline="\n")
    try:
        with sync_playwright() as p:
            page = p.chromium.launch().new_page(viewport={"width": 1080, "height": 1920})
            page.goto(page_file.as_uri())
            page.evaluate("document.fonts.ready")
            for shot in page.query_selector_all(".shot"):
                name = shot.get_attribute("id")
                shot.evaluate("e => document.querySelectorAll('.shot').forEach(o => o.style.display = o === e ? '' : 'none')")
                over = shot.evaluate("e => [...e.querySelectorAll('.q')].some(q => q.scrollHeight > q.clientHeight) || (e.matches('.faq') && e.scrollHeight > 1920)")
                assert not over, f"text does not fit: {name}"
                page.screenshot(path=str(HERE.parent / f"{name}.png"))
                print(name)
    finally:
        page_file.unlink()


if __name__ == "__main__":
    main()
