"""Regression tests for photo-region detection (photo_regions.py, the twin of PhotoRegions.kt).

    python tools/test_photo_regions.py            # synthetic cases, a few seconds
    python tools/test_photo_regions.py --bench    # + the full ground-truth benchmark (~10 min on the PC)
    python tools/test_photo_regions.py --known-gaps   # + cases we know fail (flat illustrations)

The benchmark lives in ml/data/region_bench (gitignored; build it with ml/region_bench.py collect and
ml/region_synth.py). Its floors are the 3 Dec 2026 results minus a small margin (spec 3.3.3.1). Kotlin parity:
tools/regions_parity.py.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import photo_regions as pr  # noqa: E402

W, H = 1080, 2400


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix)


def _grid(gap: int, seed: int, bg=(255, 255, 255)):
    """A 3-column grid of textured "photos" (distinct saturated base colours + noise), like an Instagram
    profile, starting below a text-free header. Returns the image and the true photo rects."""
    rng = np.random.default_rng(seed)
    img = np.empty((H, W, 3), np.uint8)
    img[:] = bg
    side = (W - 2 * gap) // 3
    photos = []
    y = 300
    k = 0
    while y + side <= H:
        for c in range(3):
            x = c * (side + gap)
            base = np.array([(k * 97) % 200 + 30, (k * 53 + 120) % 200 + 30, (k * 151 + 60) % 200 + 30])
            noise = rng.integers(-30, 31, (side, side, 3))
            img[y:y + side, x:x + side] = np.clip(base + noise, 0, 255)
            photos.append((x, y, x + side, y + side))
            k += 1
        y += side + gap
    return img, photos


def test_grids():
    """One region per photo for 0, 3 and 8 px gutters (0 px: seams), none merged, all covered."""
    for gap in (0, 3, 8):
        for bg in ((255, 255, 255), (0, 0, 0)):
            img, photos = _grid(gap, seed=gap, bg=bg)
            regs = pr.find_regions(img, (0, 0, W, H))
            for p in photos:
                best = max(_iou(p, r) for r in regs)
                assert best >= 0.8, f"gap {gap} bg {bg}: photo {p} best IoU {best:.2f}, regions {regs}"
            for r in regs:
                inside = sum(_iou(p, r) > 0 and
                             (min(p[2], r[2]) - max(p[0], r[0])) * (min(p[3], r[3]) - max(p[1], r[1]))
                             >= 0.5 * (p[2] - p[0]) * (p[3] - p[1]) for p in photos)
                assert inside <= 1, f"gap {gap} bg {bg}: region {r} holds {inside} photos"


def test_partition_and_edges():
    """Regions never overlap, stay inside the content, and reach the content edge (no 24 px strip)."""
    img, photos = _grid(0, seed=1)
    content = (0, 0, W, H)
    regs = pr.find_regions(img, content)
    for i, a in enumerate(regs):
        assert 0 <= a[0] < a[2] <= W and 0 <= a[1] < a[3] <= H
        for b in regs[i + 1:]:
            assert min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1]), (a, b)
    assert max(r[2] for r in regs) == W, "the right edge (last partial cell) must be covered"


def test_text_not_shredded():
    """White text on a coloured banner must not split into dozens of word/line regions."""
    rng = np.random.default_rng(3)
    img = np.full((H, W, 3), 255, np.uint8)
    img[1500:2100] = (20, 80, 200)
    for line in range(8):                                  # "words": white blocks with gaps
        y = 1530 + line * 70
        x = 40
        while x < W - 120:
            wlen = int(rng.integers(60, 200))
            img[y:y + 34, x:x + wlen] = 255
            img[y + 8:y + 26:4, x:x + wlen:3] = (20, 80, 200)
            x += wlen + int(rng.integers(20, 40))
    regs = pr.find_regions(img, (0, 0, W, H))
    assert len(regs) <= 3, f"{len(regs)} regions on a text banner"


def _covered(img, photo):
    """Fraction of the photo's area covered by the regions found on img."""
    regs = pr.find_regions(img, (0, 0, W, H))
    m = np.zeros((H, W), bool)
    for r in regs:
        m[r[1]:r[3], r[0]:r[2]] = True
    x0, y0, x1, y1 = photo
    return m[y0:y1, x0:x1].mean(), regs


def test_smooth_skin_closeup():
    """A smooth skin-tone close-up (photo viewer / full-screen photo) has few colour bins and low
    texture per cell, the hardest case for isPhotoCell. It must still be (almost) fully covered."""
    rng = np.random.default_rng(5)
    for noise in (1, 2, 4):          # real photos carry >= 1 level of sensor/JPEG noise
        for tone in ((224, 172, 140), (180, 120, 90), (120, 80, 60)):
            img = np.full((H, W, 3), 255, np.uint8)
            y, x = np.mgrid[0:1600, 0:W]
            shade = 0.80 + 0.20 * np.cos((x - 540) / 900) * np.cos((y - 800) / 1100)   # soft body shading
            photo = np.array(tone)[None, None] * shade[..., None] + rng.normal(0, noise, (1600, W, 3))
            img[400:2000] = np.clip(photo, 0, 255).astype(np.uint8)
            cov, regs = _covered(img, (0, 400, W, 2000))
            assert cov >= 0.9, f"skin tone {tone} noise {noise}: only {cov:.0%} covered, regions {regs}"
            assert len(regs) <= 3, f"skin tone {tone} noise {noise}: shredded into {len(regs)} regions"


def test_ui_buttons_not_photo():
    """Saturated flat UI buttons with white text (e.g. Facebook's blue 'Add Friend' button #1877F2)
    must not be detected as photo regions (phone regression, 5 Dec 2026: wasted 3 inferences/scan)."""
    img = np.full((H, W, 3), 24, np.uint8)  # dark-mode feed background
    # Two blue pill buttons with crisp white text strokes + anti-aliased edge pixels
    for bx0, bx1 in ((40, 330), (590, 1020)):
        img[1450:1570, bx0:bx1] = (24, 119, 242)
        for lx in range(bx0 + 40, bx1 - 40, 28):
            img[1495:1525, lx:lx + 12] = 255
            img[1494:1495, lx:lx + 12] = (140, 187, 248)  # anti-aliasing halo
    regs = pr.find_regions(img, (0, 0, W, H))
    assert not regs, f"saturated UI buttons falsely detected as photo regions: {regs}"


def test_gray_ui_and_tiny_avatar_not_photo():
    """Flat mid-gray UI (notification shade clock, dark-mode cards with white text) and tiny 64px
    profile avatars must not be detected as photo regions (phone regression, 5 Dec 2026)."""
    rng = np.random.default_rng(7)
    img = np.full((H, W, 3), 102, np.uint8)  # flat medium gray like Android notification shade
    # Large white clock digits with light-gray anti-aliasing on flat gray background
    for dx in range(720, 1020, 70):
        img[160:280, dx:dx + 40] = 240
        img[159:160, dx:dx + 40] = 175
        img[280:281, dx:dx + 40] = 175
    # Tiny 64x64 colorful profile avatar
    img[760:824, 950:1014] = rng.integers(30, 230, (64, 64, 3), dtype=np.uint8)
    regs = pr.find_regions(img, (0, 0, W, H))
    assert not regs, f"gray UI or tiny avatar falsely detected as photo regions: {regs}"


def test_colored_text_bubble_not_photo():
    """Dark-green/colored chat bubbles with crisp white text (e.g. WhatsApp #005C4B) must not
    trigger softCells or isPhotoCell (phone regression, 5 Dec 2026)."""
    img = np.full((H, W, 3), 18, np.uint8)  # dark chat background
    # Two WhatsApp-style dark-green message bubbles with white text strokes
    for by0, by1 in ((400, 900), (1200, 1800)):
        img[by0:by1, 60:940] = (0, 92, 75)
        for ty in range(by0 + 50, by1 - 50, 64):
            for tx in range(120, 880, 36):
                img[ty:ty + 28, tx:tx + 18] = 245
                img[ty - 1:ty, tx:tx + 18] = (120, 170, 160)  # anti-aliasing
    regs = pr.find_regions(img, (0, 0, W, H))
    assert not regs, f"colored text bubbles falsely detected as photo regions: {regs}"


def test_flat_illustration():
    """A cartoon / drawing: flat colour areas with dark outlines (drawn nudity exists). Covered >= 90%.
    KNOWN GAP (3 Dec 2026): exactly flat fills look like UI to a texture detector; not in the default run."""
    img = np.full((H, W, 3), 255, np.uint8)
    ill = np.empty((1400, 900, 3), np.uint8)
    ill[:] = (250, 220, 190)                                     # flat skin-like fill
    ill[:500] = (120, 190, 240)                                  # flat sky
    ill[900:] = (90, 160, 80)                                    # flat grass
    for k in range(0, 1400, 140):                                # outlines every 140 px
        ill[k:k + 6] = 20
        ill[:, (k * 9) // 14:(k * 9) // 14 + 6] = 20
    img[500:1900, 90:990] = ill
    cov, regs = _covered(img, (90, 500, 990, 1900))
    assert cov >= 0.9, f"illustration: only {cov:.0%} covered, regions {regs}"


BENCH_FLOORS = {"iou>=0.7": 0.64, "merged": 0.11, "area_covered": 0.975, "missed(<50%)": 0.012}


def test_bench():
    root = os.path.join(os.path.dirname(__file__), "..", "..", "..", "ml", "data", "region_bench")
    if not os.path.exists(os.path.join(root, "rects.jsonl")):
        print("  (no ml/data/region_bench: skipped)")
        return
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "ml"))
    import region_bench as rb
    m = rb.evaluate(root)
    print("  " + ", ".join(f"{k} {m[k]:.3f}" for k in BENCH_FLOORS))
    assert m["iou>=0.7"] >= BENCH_FLOORS["iou>=0.7"], m
    assert m["merged"] <= BENCH_FLOORS["merged"], m
    assert m["area_covered"] >= BENCH_FLOORS["area_covered"], m
    assert m["missed(<50%)"] <= BENCH_FLOORS["missed(<50%)"], m


if __name__ == "__main__":
    tests = [test_grids, test_partition_and_edges, test_text_not_shredded, test_smooth_skin_closeup,
             test_ui_buttons_not_photo, test_gray_ui_and_tiny_avatar_not_photo, test_colored_text_bubble_not_photo]
    if "--known-gaps" in sys.argv:
        tests.append(test_flat_illustration)
    if "--bench" in sys.argv:
        tests.append(test_bench)
    for t in tests:
        t()
        print("ok", t.__name__)
