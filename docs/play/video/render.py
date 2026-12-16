"""Render promo.html to an MP4 (1080x1920, 30 fps) by seeking every frame and piping PNGs to ffmpeg.

Usage (from the repo root, main ml/.venv has playwright):
  ml/.venv/Scripts/python docs/play/video/render.py            # full video -> docs/play/video/out/promo.mp4
  ml/.venv/Scripts/python docs/play/video/render.py 3 7.5 12   # stills at those seconds -> out/still_*.png
"""
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FPS, SECONDS = 30, 27


def main():
    OUT.mkdir(exist_ok=True)
    stills = [float(a) for a in sys.argv[1:]]
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1080, "height": 1920})
        page.goto((HERE / "promo.html").as_uri())
        page.evaluate("window.ready")
        if stills:
            for s in stills:
                page.evaluate(f"setTime({s})")
                page.screenshot(path=str(OUT / f"still_{s:05.2f}.png"))
            return
        silent = OUT / "promo_silent.mp4"
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", str(silent)],
            stdin=subprocess.PIPE)
        n = FPS * SECONDS
        for i in range(n):
            page.evaluate(f"setTime({i / FPS})")
            ff.stdin.write(page.screenshot(type="png"))
            if i % 90 == 0:
                print(f"frame {i}/{n}", flush=True)
        ff.stdin.close()
        ff.wait()
        browser.close()
    print("wrote", silent)


if __name__ == "__main__":
    main()
