"""Prototype of photo-region detection + adaptive tiling (mirrors PhotoRegions.kt).

Usage:
    python tools/photo_regions.py <screenshot.png> [<more.png> ...]

For each screenshot: finds photo-like regions by texture (no DOM, no accessibility tree),
splits them into tiles so objects reach the model at a usable scale, runs NudeNet 320n
(ONNX) on the tiles, and writes <name>_regions.png with regions (green), tiles (blue)
and detections (red) drawn on it.

Regions: texture cells -> dilate -> components -> merge -> grow edges to the page background -> XY-cut at
gutters (flat lines) and seams (photos glued with no gutter), so one region = one photo. Benchmark:
ml/region_bench.py; tests: tools/test_photo_regions.py; Kotlin parity: tools/regions_parity.py.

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
MIN_CELL_COUNT = 10   # rejects tiny 64px profile avatars dilated to 4x4 cells
MERGE_GAP = 1         # merge regions closer than 1 cell
MIN_SCALE = 0.6       # objects should reach the model at >= 0.6x
MAX_TILES = 4         # per screen; beyond that, tiles grow (scale drops). 6 cost ~780ms on Instagram
TILE_OVERLAP = 0.15
MODEL = 320
# Splitting merged regions at gutters (one region = one photo; grids glue photos together).
SPLIT_TOL = 12        # a gutter line: every sample within 12 levels per channel (flat page background)
MIN_PIECE = 128       # px, like the smallest region; thinner pieces are merged back into a neighbour
MIN_PIECE_CELLS = 6   # a piece needs >= 6 photo cells (text lines and margins have fewer)
MIN_ALONG = 8         # a line needs >= 8 samples along it to be trusted
MAX_SPLIT_DEPTH = 4   # XY-cut recursion depth
GROW = 48             # px: push each region edge outward until a flat line (page background)
SEAM_FRAC = 85        # % of samples: photos touching with no gutter split where >= 85% of a line jumps
SEAM_DIFF = 40        # a jump: > 40 levels in some channel between the lines on either side
# Soft colour areas: smooth skin close-ups / studio photos have almost no texture per cell and fail
# is_photo_cell (spec 3.3.3.1, 3 Dec 2026). A non-photo cell is "soft" when it and its 8 neighbours
# are coloured mid-tones, neighbouring cell means change gently (no UI edges) but not at all
# uniformly (CSS backgrounds are exactly flat).
SOFT_SAT = 0.10       # mean saturation of the cell (skin ~0.15-0.45; white/gray page backgrounds ~0)
SOFT_SAT_MAX = 0.65   # cap out neon flat UI buttons (e.g. Facebook blue ~90% sat)
SOFT_EDGE = 24        # max per-channel difference between the means of neighbouring cells
SOFT_RANGE = 3        # the 3x3 cell means must span >= 3 luma levels (flat buttons/CSS are < 3)
SOFT_MAX_CRANGE = 40  # high-contrast text on colored bubbles has crange ~150-200; soft skin is < 40


def is_photo_cell(px: np.ndarray) -> bool:
    """px: (16, 3) uint8 RGB samples of one cell."""
    r, g, b = px[:, 0].astype(int), px[:, 1].astype(int), px[:, 2].astype(int)
    luma = (299 * r + 587 * g + 114 * b) // 1000
    lstd = luma.std()
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = ((mx - mn) / 255.0).mean()
    colors = len(set(zip(r >> 5, g >> 5, b >> 5)))      # 3 bits per channel
    gbins = luma >> 4
    grays = len(set(gbins.tolist()))                     # 16 luma levels
    max_bin = int(np.bincount(gbins, minlength=16).max())
    colorful = colors >= 6 and grays >= 4 and sat > 0.08 and lstd > 6 and max_bin <= 12
    # Black & white / desaturated photos only: flat gray UI cards/clocks with white text have
    # 13-15/16 samples in one gray bin and <= 2 distinct midtone gray bins (phone, 5 Dec 2026).
    mid_mask = (luma > 40) & (luma < 215)
    midtones = int(mid_mask.sum())
    mid_grays = len(set(gbins[mid_mask].tolist())) if midtones else 0
    smooth_gray = midtones >= 12 and mid_grays >= 3 and sat < 0.25 and max_bin <= 11
    return colorful or smooth_gray


def _soft_cells(mask: np.ndarray, mean: np.ndarray, crange: np.ndarray) -> np.ndarray:
    """Non-photo cells inside a smooth coloured area (see SOFT_*)."""
    gh, gw = mask.shape
    r, g, b = mean[..., 0], mean[..., 1], mean[..., 2]
    luma = (299 * r + 587 * g + 114 * b) // 1000
    sat100 = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) * 100 // 255
    colored = (luma > 40) & (luma < 215) & (sat100 >= int(SOFT_SAT * 100)) & (sat100 <= int(SOFT_SAT_MAX * 100))
    out = np.zeros_like(mask)
    for y in range(gh):
        for x in range(gw):
            if mask[y, x] or not colored[y, x] or crange[y, x] > SOFT_MAX_CRANGE:
                continue
            ok, lo, hi = True, luma[y, x], luma[y, x]
            for ny in range(max(0, y - 1), min(gh, y + 2)):
                for nx in range(max(0, x - 1), min(gw, x + 2)):
                    if not colored[ny, nx] or np.abs(mean[ny, nx] - mean[y, x]).max() > SOFT_EDGE:
                        ok = False
                    lo, hi = min(lo, luma[ny, nx]), max(hi, luma[ny, nx])
            out[y, x] = ok and (hi - lo >= SOFT_RANGE or crange[y, x] >= SOFT_RANGE)
    return out


def find_regions(img: np.ndarray, content: tuple[int, int, int, int], sample: int = SAMPLE) -> list[tuple[int, int, int, int]]:
    """img: HxWx3 uint8. content: (x0, y0, x1, y1). Returns regions in image coords.
    `sample` is SAMPLE for full-size screenshots and SAMPLE/2 for half-size dumps."""
    x0, y0, x1, y1 = content
    # floor, like the Kotlin sampling (content.height() / SAMPLE rows)
    s = img[y0:y0 + (y1 - y0) // sample * sample:sample, x0:x0 + (x1 - x0) // sample * sample:sample]
    gh, gw = s.shape[0] // CELL, s.shape[1] // CELL
    mask = np.zeros((gh, gw), bool)
    mean = np.zeros((gh, gw, 3), int)       # integer cell means, like the Kotlin code
    crange = np.zeros((gh, gw), int)        # luma range of the cell's samples
    for cy in range(gh):
        for cx in range(gw):
            cell = s[cy * CELL:(cy + 1) * CELL, cx * CELL:(cx + 1) * CELL].reshape(-1, 3)
            mask[cy, cx] = is_photo_cell(cell)
            c = cell.astype(int)
            mean[cy, cx] = c.sum(0) // (CELL * CELL)
            luma = (299 * c[:, 0] + 587 * c[:, 1] + 114 * c[:, 2]) // 1000
            crange[cy, cx] = luma.max() - luma.min()
    # found = textured photo cells + soft colour cells. Soft cells make regions but never count for
    # splitting (_photo_cells uses mask): a smooth photo has "flat" lines everywhere and would shred.
    found = mask | _soft_cells(mask, mean, crange)

    # Dilate by one cell so flat areas inside a photo (sky, walls) don't split it.
    dil = found.copy()
    dil[1:, :] |= found[:-1, :]; dil[:-1, :] |= found[1:, :]
    dil[:, 1:] |= found[:, :-1]; dil[:, :-1] |= found[:, 1:]

    # 4-connected components -> bounding boxes in cells (count only found cells, not dilated ones).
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
                n += found[y, x]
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
    # A box in the last row/column of cells reaches the content edge: the < 1 cell remainder (24 px on a
    # 1080 px screen) used to be left uncovered.
    rects = [(x0 + b[0] * px, y0 + b[1] * px,
              x1 if b[2] == gw else x0 + b[2] * px, y1 if b[3] == gh else y0 + b[3] * px) for b in boxes]
    out = []
    for r in rects:
        if GROW:
            r = _grow(img, r, content, sample)
        out += _split(img, r, content, mask, sample, 0)
    return out



def _flat(v) -> bool:
    v = v.astype(np.int16)
    return bool(((v.max(0) - v.min(0)) <= SPLIT_TOL).all())


def _grow(img, r, content, sample):
    """Pushes each edge outward (<= GROW px) until a flat line (page background). Merged regions are
    >= 2 cells apart, so grown regions never overlap."""
    x0, y0, x1, y1 = r
    cx0, cy0, cx1, cy1 = content
    cols = lambda a, b: [cx0 + k * sample for k in range((cx1 - cx0) // sample) if a <= cx0 + k * sample < b]
    rows = lambda a, b: [cy0 + k * sample for k in range((cy1 - cy0) // sample) if a <= cy0 + k * sample < b]
    c = cols(x0, x1)
    for y in range(y1, min(cy1, y1 + GROW)):
        if _flat(img[y, c]):
            break
        y1 = y + 1
    for y in range(y0 - 1, max(cy0, y0 - GROW) - 1, -1):
        if _flat(img[y, c]):
            break
        y0 = y
    rr = rows(y0, y1)
    for x in range(x1, min(cx1, x1 + GROW)):
        if _flat(img[rr, x]):
            break
        x1 = x + 1
    for x in range(x0 - 1, max(cx0, x0 - GROW) - 1, -1):
        if _flat(img[rr, x]):
            break
        x0 = x
    return (x0, y0, x1, y1)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _photo_cells(mask, content, sample, r) -> int:
    """Photo cells (not dilated) whose centre lies inside r."""
    px = sample * CELL
    gh, gw = mask.shape
    ox, oy = content[0] + px // 2, content[1] + px // 2
    ca, cb = (min(gw, max(0, _ceil_div(v - ox, px))) for v in (r[0], r[2]))
    ra, rb = (min(gh, max(0, _ceil_div(v - oy, px))) for v in (r[1], r[3]))
    return int(mask[ra:rb, ca:cb].sum()) if ca < cb and ra < rb else 0


def _gutter_cuts(flags: np.ndarray, lo: int) -> list[int]:
    """flags[i]: line lo+i is uniform. Returns the middles of internal runs (not touching an end)."""
    cuts, n, i = [], len(flags), 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < n and flags[j]:
            j += 1
        if i > 0 and j < n:
            cuts.append(lo + (i + j) // 2)
        i = j
    return cuts


def _seam_cuts(v: np.ndarray, flags: np.ndarray, lo: int) -> list[int]:
    """Seams: photos glued with no gutter (0 px grids, a photo on a photo background). Line i is a seam if
    lines i-1 and i+1 differ by > SEAM_DIFF (some channel) on >= SEAM_FRAC % of the samples (skipping line i
    itself, which may be a blend of both). Keeps local maxima, never next to a flat line (gutters are cut
    at their middle instead). v: (lines, samples, 3) int16."""
    n = v.shape[1]
    cnt = (np.abs(v[2:] - v[:-2]).max(-1) > SEAM_DIFF).sum(1)          # cnt[i - 1] is line i
    ok = cnt * 100 >= SEAM_FRAC * n
    cnt = np.where(ok, cnt, -1)
    cuts, L = [], len(flags)
    for i in range(1, L - 1):
        c = cnt[i - 1]
        if c < 0 or flags[i - 1] or flags[i] or flags[i + 1]:
            continue
        if (i >= 2 and cnt[i - 2] > c) or (i < L - 2 and cnt[i] >= c):
            continue
        cuts.append(lo + i)
    return cuts


def _split(img, r, content, mask, sample, depth):
    """XY-cut: partitions region r at full-length flat lines (gutters between grid photos) and seams.
    The pieces always tile r exactly (coverage never shrinks; recall first). Lines are tested at full
    resolution across them, on the sampled rows/columns (every `sample` px) along them."""
    x0, y0, x1, y1 = r
    if depth >= MAX_SPLIT_DEPTH:
        return [r]
    cx0, cy0 = content[0], content[1]
    for horizontal in (True, False):
        if horizontal:   # rows y in [y0, y1), samples on columns cx0 + k*sample
            cols = [cx0 + k * sample for k in range((content[2] - cx0) // sample) if x0 <= cx0 + k * sample < x1]
            if len(cols) < MIN_ALONG:
                continue
            v = img[y0:y1][:, cols].astype(np.int16)          # (h, n, 3)
            lo, hi = y0, y1
        else:            # columns x in [x0, x1), samples on rows cy0 + k*sample
            rows = [cy0 + k * sample for k in range((content[3] - cy0) // sample) if y0 <= cy0 + k * sample < y1]
            if len(rows) < MIN_ALONG:
                continue
            v = img[rows][:, x0:x1].astype(np.int16).transpose(1, 0, 2)   # (w, n, 3)
            lo, hi = x0, x1
        flags = ((v.max(1) - v.min(1)) <= SPLIT_TOL).all(-1)
        cuts = _gutter_cuts(flags, lo) + _seam_cuts(v, flags, lo)
        cuts.sort()
        if not cuts:
            continue

        def piece(a, b):
            return (x0, a, x1, b) if horizontal else (a, y0, b, y1)

        # Merge away pieces that are too thin or hold too few photo cells (text, margins, a flat band).
        while cuts:
            edges = [lo] + cuts + [hi]
            bad = -1
            for i in range(len(edges) - 1):
                a, b = edges[i], edges[i + 1]
                if b - a < MIN_PIECE or _photo_cells(mask, content, sample, piece(a, b)) < MIN_PIECE_CELLS:
                    bad = i
                    break
            if bad < 0:
                break
            del cuts[bad if bad < len(cuts) else bad - 1]
        if not cuts:
            continue
        edges = [lo] + cuts + [hi]
        out = []
        for i in range(len(edges) - 1):
            out += _split(img, piece(edges[i], edges[i + 1]), content, mask, sample, depth + 1)
        return out
    return [r]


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
