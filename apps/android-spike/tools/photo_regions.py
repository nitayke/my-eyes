"""Prototype of photo-region detection + adaptive tiling (mirrors PhotoRegions.kt).

Usage:
    python tools/photo_regions.py <screenshot.png> [<more.png> ...]

For each screenshot: finds photo-like regions by texture (no DOM, no accessibility tree),
splits them into tiles so objects reach the model at a usable scale, runs NudeNet 320n
(ONNX) on the tiles, and writes <name>_regions.png with regions (green), tiles (blue)
and detections (red) drawn on it.

Keep the constants and the logic identical to PhotoRegions.kt.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# ---- constants shared with PhotoRegions.kt -------------------------------------------
SAMPLE = 8            # sample every 8th screen pixel (nearest, no blur: keeps text crisp)
CELL = 4              # a cell is 4x4 samples = 32x32 screen px
MIN_CELLS_W = 4       # regions smaller than 4x4 cells (128 px): icons, avatars, UI strips
MIN_CELLS_H = 4
MIN_CELL_COUNT = 6
MERGE_GAP = 1         # merge regions closer than 1 cell
MIN_SCALE = 0.6       # objects should reach the model at >= 0.6x
MAX_TILES = 4         # per screen; beyond that, tiles grow (scale drops). 6 cost ~780ms on Instagram
TILE_OVERLAP = 0.15
MODEL = 320


def is_photo_cell(px: np.ndarray) -> bool:
    """px: (16, 3) uint8 RGB samples of one cell."""
    r, g, b = px[:, 0].astype(int), px[:, 1].astype(int), px[:, 2].astype(int)
    luma = (299 * r + 587 * g + 114 * b) // 1000
    lstd = luma.std()
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = ((mx - mn) / 255.0).mean()
    colors = len(set(zip(r >> 5, g >> 5, b >> 5)))      # 3 bits per channel
    grays = len(set(luma >> 4))                          # 16 luma levels
    colorful = colors >= 5 and sat > 0.08 and lstd > 6
    # Black & white photos are smooth, not textured: what separates them from text and UI
    # is that most samples are mid-tones (text is nearly all black or white).
    midtones = int(((luma > 40) & (luma < 215)).sum())
    smooth_gray = midtones >= 12 and grays >= 3
    return colorful or smooth_gray


def find_regions(img: np.ndarray, content: tuple[int, int, int, int], sample: int = SAMPLE) -> list[tuple[int, int, int, int]]:
    """img: HxWx3 uint8. content: (x0, y0, x1, y1). Returns regions in image coords.
    `sample` is SAMPLE for full-size screenshots and SAMPLE/2 for half-size dumps."""
    x0, y0, x1, y1 = content
    s = img[y0:y1:sample, x0:x1:sample]
    gh, gw = s.shape[0] // CELL, s.shape[1] // CELL
    mask = np.zeros((gh, gw), bool)
    for cy in range(gh):
        for cx in range(gw):
            cell = s[cy * CELL:(cy + 1) * CELL, cx * CELL:(cx + 1) * CELL].reshape(-1, 3)
            mask[cy, cx] = is_photo_cell(cell)

    # Dilate by one cell so flat areas inside a photo (sky, walls) don't split it.
    dil = mask.copy()
    dil[1:, :] |= mask[:-1, :]; dil[:-1, :] |= mask[1:, :]
    dil[:, 1:] |= mask[:, :-1]; dil[:, :-1] |= mask[:, 1:]

    # 4-connected components -> bounding boxes in cells (count only original photo cells).
    seen = np.zeros_like(dil)
    boxes = []
    for sy in range(gh):
        for sx in range(gw):
            if not dil[sy, sx] or seen[sy, sx]:
                continue
            stack = [(sy, sx)]; seen[sy, sx] = True
            bx0, by0, bx1, by1, n = sx, sy, sx, sy, 0
            while stack:
                y, x = stack.pop()
                n += mask[y, x]
                bx0, by0, bx1, by1 = min(bx0, x), min(by0, y), max(bx1, x), max(by1, y)
                for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if 0 <= ny < gh and 0 <= nx < gw and dil[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; stack.append((ny, nx))
            if bx1 - bx0 + 1 >= MIN_CELLS_W and by1 - by0 + 1 >= MIN_CELLS_H and n >= MIN_CELL_COUNT:
                boxes.append([bx0, by0, bx1 + 1, by1 + 1])

    # Merge boxes that overlap or nearly touch.
    merged = True
    while merged:
        merged = False
        out = []
        for b in boxes:
            for o in out:
                if b[0] <= o[2] + MERGE_GAP and o[0] <= b[2] + MERGE_GAP and \
                   b[1] <= o[3] + MERGE_GAP and o[1] <= b[3] + MERGE_GAP:
                    o[:] = [min(o[0], b[0]), min(o[1], b[1]), max(o[2], b[2]), max(o[3], b[3])]
                    merged = True
                    break
            else:
                out.append(b)
        boxes = out

    px = sample * CELL
    return [(max(x0, x0 + b[0] * px), max(y0, y0 + b[1] * px),
             min(x1, x0 + b[2] * px), min(y1, y0 + b[3] * px)) for b in boxes]


def tiles_for(regions, max_tiles=MAX_TILES):
    """Splits each region into overlapping tiles of side <= `side`; grows `side` until the
    total fits the budget. Returns (tiles, side). With more regions than the budget only the
    largest are tiled (every region gives at least one tile, so the loop would never end)."""
    regions = sorted(regions, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)[:max_tiles]
    if not regions:
        return [], MODEL
    side = MODEL / MIN_SCALE
    while True:
        tiles = []
        for (x0, y0, x1, y1) in regions:
            w, h = x1 - x0, y1 - y0
            nx, ny = max(1, math.ceil(w / side)), max(1, math.ceil(h / side))
            tw = min(w, w / nx * (1 + TILE_OVERLAP)) if nx > 1 else w
            th = min(h, h / ny * (1 + TILE_OVERLAP)) if ny > 1 else h
            for j in range(ny):
                for i in range(nx):
                    tx = x0 + (w - tw) * (i / (nx - 1) if nx > 1 else 0)
                    ty = y0 + (h - th) * (j / (ny - 1) if ny > 1 else 0)
                    tiles.append((int(tx), int(ty), int(tx + tw), int(ty + th)))
        if len(tiles) <= max_tiles:
            return tiles, side
        side *= 1.25


def main() -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from tiling_experiment import detect  # ONNX NudeNet, same preprocessing as the app

    for path in sys.argv[1:]:
        im = Image.open(path).convert("RGB")
        arr = np.asarray(im)
        content = (0, 104, im.width, im.height - 68)       # Redmi 13 status/nav bars
        import time
        t = time.perf_counter()
        regions = find_regions(arr, content)
        ms = (time.perf_counter() - t) * 1000
        tiles, side = tiles_for(regions)
        draw = ImageDraw.Draw(im)
        found = {}
        for r in regions:
            draw.rectangle(r, outline=(0, 200, 0), width=6)
        for tl in tiles:
            draw.rectangle(tl, outline=(0, 90, 255), width=3)
            _, f = detect(im, tl)
            for k, v in f.items():
                found[k] = max(found.get(k, 0), v)
        body = {k: v for k, v in found.items() if not k.startswith("FACE")}
        print(f"{Path(path).name}: {len(regions)} regions, {len(tiles)} tiles "
              f"(side {side:.0f}px, scale {MODEL / side:.2f}), python {ms:.0f}ms")
        for r in regions:
            print(f"    region {r} {r[2] - r[0]}x{r[3] - r[1]}")
        print("    body: " + (", ".join(f"{k.lower()} {v:.2f}" for k, v in
                                  sorted(body.items(), key=lambda kv: -kv[1])) or "-"))
        out = Path(path).with_name(Path(path).stem + "_regions.png")
        im.save(out)


if __name__ == "__main__":
    main()
