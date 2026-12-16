package app.filterspike

import android.graphics.Bitmap
import android.graphics.Rect
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Finds photo-like regions on a screenshot by texture alone (no DOM, no accessibility tree)
 * and splits them into tiles so objects reach the model at a usable scale.
 *
 * Why: two full-width tiles shrink the screen ~4x, so people in group photos reach the
 * 320px model a few pixels wide and nothing is detected. Cropping to the photo fixes that.
 *
 * The single implementation: PC scripts run this file on the JVM through tools/photo_regions.py.
 */
object PhotoRegions {

    const val SAMPLE = 8          // sample every 8th screen pixel (nearest: keeps text crisp)
    const val CELL = 4            // a cell is 4x4 samples = 32x32 screen px
    private const val MIN_CELLS_W = 4   // smaller than 4x4 cells (128px): icons, avatars, UI strips
    private const val MIN_CELLS_H = 4
    private const val MIN_CELL_COUNT = 10  // rejects tiny 64px profile avatars dilated to 4x4 cells
    private const val MERGE_GAP = 1
    // Splitting merged regions at gutters (one region = one photo; grids glue photos together).
    private const val SPLIT_TOL = 30        // a gutter line: every sample within 30 levels per channel (12 missed
                                            // light-gray gutters crossed by a tinted banner; phone screens, 14 Dec 2026)
    private const val MIN_PIECE = 128       // px, like the smallest region; thinner pieces are merged back
    private const val MIN_PIECE_CELLS = 6   // a piece needs >= 6 photo cells (text lines and margins have fewer)
    private const val TRIM_CELLS = 2        // an end piece with < 2 found cells (texture + soft) is trimmed, not merged,
    private const val TRIM_CONTRAST = 120   // ... if it holds text/UI contrast (luma range >= 120); smooth photo edges don't
    private const val MIN_ALONG = 8         // a line needs >= 8 samples along it to be trusted
    private const val MAX_SPLIT_DEPTH = 4   // XY-cut recursion depth
    private const val GROW = 48             // px: push each region edge outward until a flat line (page background)
    private const val GROW_SMOOTH = 160     // px: up/down to here over any line; sideways only over smooth lines (see grow)
    private const val SEAM_FRAC = 75        // % of samples: photos touching with no gutter split where >= 75% of a line jumps (85 missed
                                            // seams where a strip matches across, e.g. coloured news cards)
    private const val SEAM_DIFF = 40        // a jump: > 40 levels in some channel between the lines on either side
    // Soft colour areas (smooth skin close-ups, studio photos) fail isPhotoCell; see softCells().
    private const val SOFT_SAT100 = 10      // mean saturation >= 0.10 (skin ~0.15-0.45; white/gray ~0)
    private const val SOFT_SAT100_MAX = 65  // cap out neon flat UI buttons (e.g. Facebook blue ~90% sat)
    private const val SOFT_EDGE = 24        // max per-channel difference between neighbouring cell means
    private const val SOFT_RANGE = 3        // 3x3 cell means span >= 3 luma levels (flat buttons/CSS are < 3)
    private const val SOFT_MAX_CRANGE = 40  // high-contrast text on colored bubbles has crange ~150-200; soft skin is < 40
    // Dark photos (night, dim rooms) fail both colour tests: all samples sit in 2-3 coarse bins.
    private const val TEXT_FLAT = 8         // text on a flat fill: >= 8 of 16 samples within +-6 levels of one value
    private const val TEXT_RANGE = 120      // ... and a luma range >= 120 (light strokes on it)

    private const val DARK_MEAN = 80        // mean luma below 80
    private const val DARK_MAX = 128        // no light text/icons (dark-mode UI is near-black with light strokes)
    private const val DARK_LEVELS = 7       // >= 7 distinct luma levels (2-level steps) among the 16 samples

    /**
     * Clean-up of the photo-cell map's mask (model mode only; the colour rules keep their own path). Experimental
     * knobs: the PC bench sets them through tools/regions_jvm (env PR_TUNE); the app uses the defaults.
     * [minNeighbours]: a mask cell needs >= this many mask cells among its 8 neighbours (0 = off): stray cells and
     * 1-cell bridges (wallpaper doodles, a text line) otherwise glue photos and UI into one big component.
     * [tighten]: each final piece shrinks to the bounding box of the mask cells inside it (+ [tightenPad] px), then
     * grows back over non-flat photo edges as usual, never past the piece.
     * [minFill] (% of the piece's cells that are mask cells; 0 = off): a piece below it is dropped unless it holds a
     * solid [solidCells] x [solidCells] block of mask cells (a real photo always has a dense core).
     */
    data class ModelTune(val minNeighbours: Int = 0, val tighten: Boolean = false, val tightenPad: Int = 0,
                         val minFill: Int = 0, val solidCells: Int = 3)

    @Volatile internal var tune = ModelTune()

    /**
     * Photo regions inside [content] (bitmap coordinates), in bitmap coordinates.
     * [cellMask] (optional, gw x gh row-major on this content's cell grid): photo cells from the photo-cell map model
     * (ml/cellmap.py); it replaces the colour rules (isPhotoCell, isDarkCell, softCells). Boxes, growing and splitting
     * stay the same. Null = the colour rules, as before. [union]: the colour rules run as before and the model's cells
     * are added to them (never loses a photo the rules find; costs the extra area of both).
     */
    fun find(bmp: Bitmap, content: Rect, cellMask: BooleanArray? = null, union: Boolean = false): List<Rect> {
        if (content.width() < SAMPLE * CELL || content.height() < SAMPLE * CELL) return emptyList()
        val sw = content.width() / SAMPLE
        val sh = content.height() / SAMPLE
        val gw = sw / CELL
        val gh = sh / CELL
        require(cellMask == null || cellMask.size == gw * gh) { "cellMask ${cellMask?.size} != ${gw}x$gh cells" }

        val raw = readPixels(bmp)
        val bw = bmp.width
        // Nearest-neighbour sampling (ARGB for the cell tests; raw keeps the bitmap's byte order).
        val samples = IntArray(sw * sh)
        for (y in 0 until sh) {
            val row = (content.top + y * SAMPLE) * bw + content.left
            for (x in 0 until sw) samples[y * sw + x] = argb(raw[row + x * SAMPLE])
        }

        val mask = BooleanArray(gw * gh)
        val mean = IntArray(3 * gw * gh)      // integer RGB means per cell
        val crange = IntArray(gw * gh)        // luma range of the cell's samples
        val cell = IntArray(CELL * CELL)
        for (cy in 0 until gh) for (cx in 0 until gw) {
            var k = 0
            for (dy in 0 until CELL) for (dx in 0 until CELL) {
                cell[k++] = samples[(cy * CELL + dy) * sw + cx * CELL + dx]
            }
            val i = cy * gw + cx
            if (cellMask != null && !union) { mask[i] = cellMask[i]; continue }
            mask[i] = isPhotoCell(cell)
            if (!mask[i]) mask[i] = isDarkCell(cell)
            var sr = 0; var sg = 0; var sb = 0; var lo = 255; var hi = 0
            for (p in cell) {
                val r = (p shr 16) and 0xFF; val g = (p shr 8) and 0xFF; val b = p and 0xFF
                sr += r; sg += g; sb += b
                val l = (299 * r + 587 * g + 114 * b) / 1000
                lo = min(lo, l); hi = max(hi, l)
            }
            mean[3 * i] = sr / cell.size; mean[3 * i + 1] = sg / cell.size; mean[3 * i + 2] = sb / cell.size
            crange[i] = hi - lo
        }
        // found = textured photo cells (incl. dark ones) + soft colour cells. Soft cells make regions but never count
        // for splitting (the integral image below uses mask): a smooth photo has "flat" lines everywhere.
        val modelOnly = cellMask != null && !union
        val tn = tune
        if (modelOnly && tn.minNeighbours > 0) {
            val keep = BooleanArray(gw * gh)
            for (y in 0 until gh) for (x in 0 until gw) {
                val i = y * gw + x
                if (!mask[i]) continue
                var nb = 0
                for (ny in max(0, y - 1)..min(gh - 1, y + 1)) for (nx in max(0, x - 1)..min(gw - 1, x + 1)) {
                    if ((ny != y || nx != x) && mask[ny * gw + nx]) nb++
                }
                keep[i] = nb >= tn.minNeighbours
            }
            keep.copyInto(mask)
        }
        val found = if (modelOnly) mask.copyOf() else softCells(mask, mean, crange, gw, gh)
        for (i in found.indices) found[i] = found[i] || mask[i]

        // Dilate by one cell so flat areas inside a photo (sky, walls) don't split it. Not for the model's mask: it
        // already marks flat photo areas, and dilating it pulls the UI row next to every photo into its region.
        val dil = found.copyOf()
        if (!modelOnly) for (y in 0 until gh) for (x in 0 until gw) {
            if (!found[y * gw + x]) continue
            if (y > 0) dil[(y - 1) * gw + x] = true
            if (y < gh - 1) dil[(y + 1) * gw + x] = true
            if (x > 0) dil[y * gw + x - 1] = true
            if (x < gw - 1) dil[y * gw + x + 1] = true
        }
        // Union: the model's cells join after the colour rules' dilation (model cells are not dilated, see above).
        if (cellMask != null && union) for (i in mask.indices) if (cellMask[i]) { mask[i] = true; found[i] = true; dil[i] = true }

        // 4-connected components -> boxes in cells (counting found cells, not dilated ones).
        val seen = BooleanArray(gw * gh)
        val stack = IntArray(gw * gh)
        var boxes = ArrayList<IntArray>()
        for (start in 0 until gw * gh) {
            if (!dil[start] || seen[start]) continue
            var sp = 0
            stack[sp++] = start; seen[start] = true
            var x0 = gw; var y0 = gh; var x1 = -1; var y1 = -1; var n = 0
            while (sp > 0) {
                val i = stack[--sp]
                val x = i % gw; val y = i / gw
                if (found[i]) n++
                x0 = min(x0, x); y0 = min(y0, y); x1 = max(x1, x); y1 = max(y1, y)
                if (y + 1 < gh && dil[i + gw] && !seen[i + gw]) { seen[i + gw] = true; stack[sp++] = i + gw }
                if (y > 0 && dil[i - gw] && !seen[i - gw]) { seen[i - gw] = true; stack[sp++] = i - gw }
                if (x + 1 < gw && dil[i + 1] && !seen[i + 1]) { seen[i + 1] = true; stack[sp++] = i + 1 }
                if (x > 0 && dil[i - 1] && !seen[i - 1]) { seen[i - 1] = true; stack[sp++] = i - 1 }
            }
            if (x1 - x0 + 1 >= MIN_CELLS_W && y1 - y0 + 1 >= MIN_CELLS_H && n >= MIN_CELL_COUNT) {
                boxes += intArrayOf(x0, y0, x1 + 1, y1 + 1)
            }
        }

        // Merge boxes that overlap or nearly touch.
        var merged = true
        while (merged) {
            merged = false
            val out = ArrayList<IntArray>()
            for (b in boxes) {
                val o = out.firstOrNull {
                    b[0] <= it[2] + MERGE_GAP && it[0] <= b[2] + MERGE_GAP &&
                        b[1] <= it[3] + MERGE_GAP && it[1] <= b[3] + MERGE_GAP
                }
                if (o != null) {
                    o[0] = min(o[0], b[0]); o[1] = min(o[1], b[1]); o[2] = max(o[2], b[2]); o[3] = max(o[3], b[3])
                    merged = true
                } else out += b
            }
            boxes = out
        }

        val px = SAMPLE * CELL
        // Integral image of the photo cells: photo-cell counts of any piece in O(1).
        val cum = IntArray((gh + 1) * (gw + 1))
        for (y in 0 until gh) for (x in 0 until gw) {
            cum[(y + 1) * (gw + 1) + x + 1] = (if (mask[y * gw + x]) 1 else 0) +
                cum[y * (gw + 1) + x + 1] + cum[(y + 1) * (gw + 1) + x] - cum[y * (gw + 1) + x]
        }
        // Same for found cells (texture + soft colour): an end piece with too few of them is text or UI, not photo.
        val cumF = IntArray((gh + 1) * (gw + 1))
        for (y in 0 until gh) for (x in 0 until gw) {
            cumF[(y + 1) * (gw + 1) + x + 1] = (if (found[y * gw + x]) 1 else 0) +
                cumF[y * (gw + 1) + x + 1] + cumF[(y + 1) * (gw + 1) + x] - cumF[y * (gw + 1) + x]
        }
        val out = ArrayList<Rect>()
        for (b in boxes) {
            // A box in the last row/column of cells reaches the content edge: the < 1 cell remainder
            // (24 px on a 1080 px screen) used to be left uncovered.
            val r = Rect(
                content.left + b[0] * px, content.top + b[1] * px,
                if (b[2] == gw) content.right else content.left + b[2] * px,
                if (b[3] == gh) content.bottom else content.top + b[3] * px
            )
            val g = Grid(raw, bw, content, max(r.width(), r.height()) + 2 * GROW_SMOOTH, cum, cumF, gw, gh)
            grow(g, r)
            if (!modelOnly || (!tn.tighten && tn.minFill <= 0)) {
                split(g, r.left, r.top, r.right, r.bottom, 0, out)
                continue
            }
            val pieces = ArrayList<Rect>()
            split(g, r.left, r.top, r.right, r.bottom, 0, pieces)
            for (q in pieces) {
                val t = if (tn.tighten) tightened(g, mask, q, tn.tightenPad) ?: continue else q
                if (tn.minFill > 0 && sparse(g, mask, t, tn.minFill, tn.solidCells)) continue
                out += t
            }
        }
        return out
    }

    /** Cell index range [c0, c1) x [r0, r1) of the cells whose centre lies inside the rect (as photoCells). */
    private fun cellRange(g: Grid, q: Rect): IntArray {
        val px = SAMPLE * CELL
        val ox = g.content.left + px / 2; val oy = g.content.top + px / 2
        return intArrayOf(ceilDiv(q.left - ox, px).coerceIn(0, g.gw), ceilDiv(q.top - oy, px).coerceIn(0, g.gh),
            ceilDiv(q.right - ox, px).coerceIn(0, g.gw), ceilDiv(q.bottom - oy, px).coerceIn(0, g.gh))
    }

    /**
     * The piece shrunk to the bounding box of its mask cells (+ pad px), then grown back over non-flat lines (photo
     * edges whose cells the map left out) without leaving the piece. Null when the piece holds no mask cell.
     */
    private fun tightened(g: Grid, mask: BooleanArray, q: Rect, pad: Int): Rect? {
        val (c0, r0, c1, r1) = cellRange(g, q)
        var x0 = Int.MAX_VALUE; var y0 = Int.MAX_VALUE; var x1 = -1; var y1 = -1
        for (y in r0 until r1) for (x in c0 until c1) if (mask[y * g.gw + x]) {
            x0 = min(x0, x); y0 = min(y0, y); x1 = max(x1, x); y1 = max(y1, y)
        }
        if (x1 < 0) return null
        val px = SAMPLE * CELL
        val t = Rect(max(q.left, g.content.left + x0 * px - pad), max(q.top, g.content.top + y0 * px - pad),
            min(q.right, if (x1 + 1 == g.gw) g.content.right else g.content.left + (x1 + 1) * px + pad),
            min(q.bottom, if (y1 + 1 == g.gh) g.content.bottom else g.content.top + (y1 + 1) * px + pad))
        if (t.left == q.left && t.top == q.top && t.right == q.right && t.bottom == q.bottom) return q
        grow(g, t)
        t.left = max(t.left, q.left); t.top = max(t.top, q.top); t.right = min(t.right, q.right); t.bottom = min(t.bottom, q.bottom)
        return t
    }

    /** Fewer than minFill % of the piece's cells are mask cells and no solid k x k block of them exists. */
    private fun sparse(g: Grid, mask: BooleanArray, q: Rect, minFill: Int, k: Int): Boolean {
        val (c0, r0, c1, r1) = cellRange(g, q)
        val n = (c1 - c0) * (r1 - r0)
        if (n <= 0) return true
        val on = photoCells(g, q.left, q.top, q.right, q.bottom)
        if (on * 100 >= minFill * n) return false
        val w = g.gw + 1
        for (y in r0..r1 - k) for (x in c0..c1 - k) {
            val s = g.cum[(y + k) * w + x + k] - g.cum[y * w + x + k] - g.cum[(y + k) * w + x] + g.cum[y * w + x]
            if (s == k * k) return false
        }
        return true
    }

    /**
     * Non-photo cells inside a smooth coloured area: the cell and its 8 neighbours are coloured
     * mid-tones, neighbouring means differ by <= SOFT_EDGE, and the 3x3 means (or the cell's own
     * samples) span >= SOFT_RANGE luma levels.
     */
    private fun softCells(mask: BooleanArray, mean: IntArray, crange: IntArray, gw: Int, gh: Int): BooleanArray {
        val n = gw * gh
        val luma = IntArray(n)
        val colored = BooleanArray(n)
        for (i in 0 until n) {
            val r = mean[3 * i]; val g = mean[3 * i + 1]; val b = mean[3 * i + 2]
            luma[i] = (299 * r + 587 * g + 114 * b) / 1000
            val sat100 = (max(r, max(g, b)) - min(r, min(g, b))) * 100 / 255
            colored[i] = luma[i] in 41..214 && sat100 in SOFT_SAT100..SOFT_SAT100_MAX
        }
        val out = BooleanArray(n)
        for (y in 0 until gh) for (x in 0 until gw) {
            val i = y * gw + x
            if (mask[i] || !colored[i] || crange[i] > SOFT_MAX_CRANGE) continue
            var ok = true; var lo = luma[i]; var hi = luma[i]
            for (ny in max(0, y - 1)..min(gh - 1, y + 1)) for (nx in max(0, x - 1)..min(gw - 1, x + 1)) {
                val j = ny * gw + nx
                if (!colored[j] || abs(mean[3 * j] - mean[3 * i]) > SOFT_EDGE ||
                    abs(mean[3 * j + 1] - mean[3 * i + 1]) > SOFT_EDGE || abs(mean[3 * j + 2] - mean[3 * i + 2]) > SOFT_EDGE) ok = false
                lo = min(lo, luma[j]); hi = max(hi, luma[j])
            }
            out[i] = ok && (hi - lo >= SOFT_RANGE || crange[i] >= SOFT_RANGE)
        }
        return out
    }

    /** Reused between scans (find() runs on one worker thread): a full screen is ~10 MB. */
    private var rawPixels = IntArray(0)
    private var rawOf: Bitmap? = null
    private var rawGen = -1

    /**
     * The whole bitmap as ints in its memory byte order (R, G, B, A bytes: 0xAABBGGRR on little-endian ARM and x86).
     * One copyPixelsToBuffer is a memory copy; getPixels converts every pixel and cost 15-45 ms per scan on the
     * Redmi 13 (6 Dec 2026). Lines and seams compare channels with one tolerance, so they read this order as is;
     * luma and the cell tests convert with [argb] / [luma].
     */
    internal fun readPixels(bmp: Bitmap): IntArray {
        // CellMap reads the same bitmap just before find(): one copy per scan (generationId changes on any edit).
        if (rawOf === bmp && rawGen == bmp.generationId) return rawPixels
        val n = bmp.width * bmp.height
        if (rawPixels.size < n) rawPixels = IntArray(n)
        if (bmp.config == Bitmap.Config.ARGB_8888 && bmp.rowBytes == bmp.width * 4 &&
            java.nio.ByteOrder.nativeOrder() == java.nio.ByteOrder.LITTLE_ENDIAN) {
            // One copy straight into the int array (R,G,B,A bytes read as little-endian ints = 0xAABBGGRR);
            // a direct ByteBuffer plus asIntBuffer().get() copied the ~10 MB frame twice.
            bmp.copyPixelsToBuffer(java.nio.IntBuffer.wrap(rawPixels, 0, n))
        } else {
            bmp.getPixels(rawPixels, 0, bmp.width, 0, 0, bmp.width, bmp.height)
            for (i in 0 until n) rawPixels[i] = argb(rawPixels[i])    // ARGB -> the same 0xAABBGGRR order (a swap)
        }
        rawOf = bmp; rawGen = bmp.generationId
        return rawPixels
    }

    /** 0xAABBGGRR <-> 0xAARRGGBB (swaps the R and B bytes; its own inverse). */
    private fun argb(p: Int) = (p and 0xFF00FF00.toInt()) or ((p and 0xFF) shl 16) or ((p shr 16) and 0xFF)

    /** Luma of a raw (0xAABBGGRR) pixel. */
    private fun luma(p: Int) = (299 * (p and 0xFF) + 587 * ((p shr 8) and 0xFF) + 114 * ((p shr 16) and 0xFF)) / 1000

    /** The whole bitmap's pixels (bitmap coordinates: left = top = 0) plus the cell integrals of one find(). */
    private class Grid(val buf: IntArray, val w: Int, val content: Rect, maxSide: Int, val cum: IntArray, val cumF: IntArray,
                       val gw: Int, val gh: Int) {
        val left = 0
        val top = 0
        val bases = IntArray(maxSide / SAMPLE + 1)
    }

    private fun ceilDiv(a: Int, b: Int) = Math.floorDiv(a + b - 1, b)

    /** Photo cells (not dilated) whose centre lies inside the rect; [all] counts soft colour cells too. */
    private fun photoCells(g: Grid, x0: Int, y0: Int, x1: Int, y1: Int, all: Boolean = false): Int {
        val px = SAMPLE * CELL
        val ox = g.content.left + px / 2; val oy = g.content.top + px / 2
        val ca = ceilDiv(x0 - ox, px).coerceIn(0, g.gw); val cb = ceilDiv(x1 - ox, px).coerceIn(0, g.gw)
        val ra = ceilDiv(y0 - oy, px).coerceIn(0, g.gh); val rb = ceilDiv(y1 - oy, px).coerceIn(0, g.gh)
        if (ca >= cb || ra >= rb) return 0
        val w = g.gw + 1
        val c = if (all) g.cumF else g.cum
        return c[rb * w + cb] - c[ra * w + cb] - c[rb * w + ca] + c[ra * w + ca]
    }

    /**
     * Text or UI: some sampled pixels of the piece differ in luma by >= TRIM_CONTRAST (dark strokes on a light
     * page or the reverse). The edge of a smooth photo (skin, sky) never does, so it is never trimmed.
     */
    private fun texty(g: Grid, x0: Int, y0: Int, x1: Int, y1: Int): Boolean {
        var lo = 255; var hi = 0
        var y = y0 + SAMPLE / 2
        while (y < y1) {
            var x = x0 + SAMPLE / 2
            val row = (y - g.top) * g.w - g.left
            while (x < x1) {
                val l = luma(g.buf[row + x])
                if (l < lo) lo = l
                if (l > hi) hi = l
                if (hi - lo >= TRIM_CONTRAST) return true
                x += SAMPLE / 2
            }
            y += SAMPLE / 2
        }
        return false
    }

    /**
     * A line is flat if every sample buf[bases[j] + o] (j < n) is within SPLIT_TOL per channel.
     * Lines through a photo usually fail on the 2nd or 3rd sample.
     */
    private fun lineFlat(buf: IntArray, bases: IntArray, n: Int, o: Int): Boolean {
        val p0 = buf[bases[0] + o]
        var rl = (p0 shr 16) and 0xFF; var rh = rl
        var gl = (p0 shr 8) and 0xFF; var gh = gl
        var bl = p0 and 0xFF; var bh = bl
        for (j in 1 until n) {
            val p = buf[bases[j] + o]
            val r = (p shr 16) and 0xFF; val gg = (p shr 8) and 0xFF; val b = p and 0xFF
            if (r < rl) rl = r else if (r > rh) rh = r
            if (gg < gl) gl = gg else if (gg > gh) gh = gg
            if (b < bl) bl = b else if (b > bh) bh = b
            if (rh - rl > SPLIT_TOL || gh - gl > SPLIT_TOL || bh - bl > SPLIT_TOL) return false
        }
        return true
    }

    private fun flatLines(buf: IntArray, bases: IntArray, n: Int, off0: Int, step: Int, len: Int) =
        BooleanArray(len) { lineFlat(buf, bases, n, off0 + it * step) }

    /**
     * Seams: photos glued with no gutter (0 px grids, a photo on a photo background). Line i is a seam if
     * lines i-1 and i+1 differ by > SEAM_DIFF (some channel) on >= SEAM_FRAC % of the samples (skipping
     * line i, which may be a blend of both). Keeps local maxima, never next to a flat line (gutters are
     * cut at their middle). A line stops counting once it cannot reach the threshold (cnt = -1).
     */
    private fun seamCuts(buf: IntArray, bases: IntArray, n: Int, off0: Int, step: Int, flags: BooleanArray,
                         lo: Int, cuts: ArrayList<Int>) {
        val len = flags.size
        if (len < 3) return
        val need = (SEAM_FRAC * n + 99) / 100                 // smallest count with count * 100 >= SEAM_FRAC * n
        val cnt = IntArray(len)                                // cnt[i]: line i (0 and len-1 unused)
        for (i in 1 until len - 1) {
            val a = off0 + (i - 1) * step; val b = off0 + (i + 1) * step
            var c = 0; var miss = 0
            for (j in 0 until n) {
                val p = buf[bases[j] + a]; val q = buf[bases[j] + b]
                val d = max(abs(((p shr 16) and 0xFF) - ((q shr 16) and 0xFF)),
                    max(abs(((p shr 8) and 0xFF) - ((q shr 8) and 0xFF)), abs((p and 0xFF) - (q and 0xFF))))
                if (d > SEAM_DIFF) c++ else if (++miss > n - need) break
            }
            cnt[i] = if (c >= need) c else -1
        }
        for (i in 1 until len - 1) {
            val c = cnt[i]
            if (c < 0 || flags[i - 1] || flags[i] || flags[i + 1]) continue
            if ((i >= 2 && cnt[i - 1] > c) || (i < len - 2 && cnt[i + 1] >= c)) continue
            cuts += lo + i
        }
        cuts.sort()
    }

    /** Offsets of the sampled columns inside [x0, x1) (for horizontal lines); returns their count. */
    private fun colBases(g: Grid, x0: Int, x1: Int): Int {
        var n = 0
        var x = g.content.left + ceilDiv(x0 - g.content.left, SAMPLE) * SAMPLE
        val xEnd = min(x1, g.content.left + g.content.width() / SAMPLE * SAMPLE)
        while (x < xEnd) { g.bases[n++] = x - g.left; x += SAMPLE }
        return n
    }

    /** Offsets of the sampled rows inside [y0, y1) (for vertical lines); returns their count. */
    private fun rowBases(g: Grid, y0: Int, y1: Int): Int {
        var n = 0
        var y = g.content.top + ceilDiv(y0 - g.content.top, SAMPLE) * SAMPLE
        val yEnd = min(y1, g.content.top + g.content.height() / SAMPLE * SAMPLE)
        while (y < yEnd) { g.bases[n++] = (y - g.top) * g.w; y += SAMPLE }
        return n
    }

    /**
     * Pushes each edge of r outward until a flat line (page background). Top and bottom: up to GROW_SMOOTH px (text
     * above or below a photo has flat gaps between its lines, so they stop there). Left and right: up to GROW px over
     * any line, then up to GROW_SMOOTH px over smooth lines only (lineSmooth): a vertical line through a headline
     * column is never flat, so it would be eaten. Recovers photo edges whose cells looked flat (white borders, a
     * wide band of sky or skin). Merged regions are >= 2 cells apart and grown edges stop at the flat gutter.
     */
    private fun grow(g: Grid, r: Rect) {
        var n = colBases(g, r.left, r.right)
        if (n > 0) {
            var y = r.bottom
            while (y < min(g.content.bottom, r.bottom + GROW_SMOOTH) && !lineFlat(g.buf, g.bases, n, (y - g.top) * g.w)) y++
            val bottom = y
            y = r.top - 1
            while (y >= max(g.content.top, r.top - GROW_SMOOTH) && !lineFlat(g.buf, g.bases, n, (y - g.top) * g.w)) y--
            r.top = y + 1; r.bottom = bottom
        }
        n = rowBases(g, r.top, r.bottom)
        if (n > 0) {
            var x = r.right
            while (x < min(g.content.right, r.right + GROW_SMOOTH) && growsInto(g, n, x - g.left, x - r.right)) x++
            val right = x
            x = r.left - 1
            while (x >= max(g.content.left, r.left - GROW_SMOOTH) && growsInto(g, n, x - g.left, r.left - 1 - x)) x--
            r.left = x + 1; r.right = right
        }
    }

    private fun growsInto(g: Grid, n: Int, o: Int, dist: Int) =
        !lineFlat(g.buf, g.bases, n, o) && (dist < GROW || lineSmooth(g.buf, g.bases, n, o))

    /** No text/UI contrast along the line: sampled lumas span < TRIM_CONTRAST. */
    private fun lineSmooth(buf: IntArray, bases: IntArray, n: Int, o: Int): Boolean {
        var lo = 255; var hi = 0
        for (j in 0 until n) {
            val l = luma(buf[bases[j] + o])
            if (l < lo) lo = l
            if (l > hi) hi = l
            if (hi - lo >= TRIM_CONTRAST) return false
        }
        return true
    }

    /** Middles of internal runs of flat lines (runs touching either end are not gutters). */
    private fun gutterCuts(flags: BooleanArray, lo: Int): ArrayList<Int> {
        val cuts = ArrayList<Int>()
        val n = flags.size
        var i = 0
        while (i < n) {
            if (!flags[i]) { i++; continue }
            var j = i
            while (j < n && flags[j]) j++
            if (i > 0 && j < n) cuts += lo + (i + j) / 2
            i = j
        }
        return cuts
    }

    /**
     * XY-cut: partitions a region at full-length flat lines (gutters between grid photos) and seams. The
     * pieces always tile the region exactly (coverage never shrinks; recall first). Lines are tested
     * at full resolution across them, on the sampled rows/columns (every SAMPLE px) along them.
     */
    private fun split(g: Grid, x0: Int, y0: Int, x1: Int, y1: Int, depth: Int, out: MutableList<Rect>) {
        if (depth >= MAX_SPLIT_DEPTH) { out += Rect(x0, y0, x1, y1); return }
        for (horizontal in booleanArrayOf(true, false)) {
            val lo: Int; val hi: Int
            val flags: BooleanArray
            var n = 0
            if (horizontal) {      // rows y in [y0, y1), samples on the sampled columns inside [x0, x1)
                n = colBases(g, x0, x1)
                if (n < MIN_ALONG) continue
                lo = y0; hi = y1
                flags = flatLines(g.buf, g.bases, n, (y0 - g.top) * g.w, g.w, y1 - y0)
            } else {               // columns x in [x0, x1), samples on the sampled rows inside [y0, y1)
                n = rowBases(g, y0, y1)
                if (n < MIN_ALONG) continue
                lo = x0; hi = x1
                flags = flatLines(g.buf, g.bases, n, x0 - g.left, 1, x1 - x0)
            }
            val cuts = gutterCuts(flags, lo)
            if (horizontal) seamCuts(g.buf, g.bases, n, (y0 - g.top) * g.w, g.w, flags, lo, cuts)
            else seamCuts(g.buf, g.bases, n, x0 - g.left, 1, flags, lo, cuts)
            if (cuts.isEmpty()) continue
            // An end piece beyond a gutter with almost no photo content (texture or soft colour) is a headline or
            // UI next to the photo: trim it instead of merging it back (the photo then reaches the model larger).
            var a0 = lo; var b0 = hi
            while (cuts.isNotEmpty()) {
                val first = if (horizontal) photoCells(g, x0, a0, x1, cuts[0], true) else photoCells(g, a0, y0, cuts[0], y1, true)
                val last = if (horizontal) photoCells(g, x0, cuts.last(), x1, b0, true) else photoCells(g, cuts.last(), y0, b0, y1, true)
                if (first < TRIM_CELLS && (if (horizontal) texty(g, x0, a0, x1, cuts[0]) else texty(g, a0, y0, cuts[0], y1)))
                    a0 = cuts.removeAt(0)
                else if (last < TRIM_CELLS && (if (horizontal) texty(g, x0, cuts.last(), x1, b0) else texty(g, cuts.last(), y0, b0, y1)))
                    b0 = cuts.removeAt(cuts.size - 1)
                else break
            }
            if (a0 != lo || b0 != hi) {   // a trim is not a split level: same depth
                if (horizontal) split(g, x0, a0, x1, b0, depth, out) else split(g, a0, y0, b0, y1, depth, out)
                return
            }
            // Merge away pieces that are too thin or hold too few photo cells (text, margins, a flat band).
            while (cuts.isNotEmpty()) {
                var bad = -1
                for (i in 0..cuts.size) {
                    val a = if (i == 0) lo else cuts[i - 1]
                    val b = if (i == cuts.size) hi else cuts[i]
                    val cells = if (horizontal) photoCells(g, x0, a, x1, b) else photoCells(g, a, y0, b, y1)
                    if (b - a < MIN_PIECE || cells < MIN_PIECE_CELLS) { bad = i; break }
                }
                if (bad < 0) break
                cuts.removeAt(if (bad < cuts.size) bad else bad - 1)
            }
            if (cuts.isEmpty()) continue
            for (i in 0..cuts.size) {
                val a = if (i == 0) lo else cuts[i - 1]
                val b = if (i == cuts.size) hi else cuts[i]
                if (horizontal) split(g, x0, a, x1, b, depth + 1, out) else split(g, a, y0, b, y1, depth + 1, out)
            }
            return
        }
        out += Rect(x0, y0, x1, y1)
    }

    /**
     * Colorful texture, or smooth mid-tones (black & white photos are smooth, not textured;
     * text is nearly all black or white). Text and flat UI fail both.
     */
    private fun isPhotoCell(px: IntArray): Boolean {
        val colorBits = LongArray(8)     // 512 bins: 3 bits per channel
        val grayCounts = IntArray(16)    // 16 luma levels: rejects flat gray UI + white text
        var grayBits = 0
        var midGrayBits = 0
        var sum = 0.0; var sumSq = 0.0; var sat = 0.0
        var midtones = 0
        for (p in px) {
            val r = (p shr 16) and 0xFF; val g = (p shr 8) and 0xFF; val b = p and 0xFF
            val luma = (299 * r + 587 * g + 114 * b) / 1000
            sum += luma; sumSq += luma.toDouble() * luma
            sat += (max(r, max(g, b)) - min(r, min(g, b))) / 255.0
            val bin = ((r shr 5) shl 6) or ((g shr 5) shl 3) or (b shr 5)
            colorBits[bin shr 6] = colorBits[bin shr 6] or (1L shl (bin and 63))
            val gb = luma shr 4
            grayCounts[gb]++
            grayBits = grayBits or (1 shl gb)
            if (luma in 41..214) {
                midtones++
                midGrayBits = midGrayBits or (1 shl gb)
            }
        }
        val n = px.size
        val mean = sum / n
        val lstd = sqrt(max(0.0, sumSq / n - mean * mean))
        val colors = colorBits.sumOf { java.lang.Long.bitCount(it) }
        val grays = Integer.bitCount(grayBits)
        val midGrays = Integer.bitCount(midGrayBits)
        var maxBin = 0
        for (c in grayCounts) if (c > maxBin) maxBin = c
        val meanSat = sat / n
        val colorful = colors >= 6 && grays >= 4 && meanSat > 0.08 && lstd > 6 && maxBin <= 12
        // Black & white / desaturated photos only: flat gray UI cards/clocks with white text have
        // 13-15/16 samples in one gray bin and <= 2 distinct midtone gray bins (phone, 5 Dec 2026).
        val smoothGray = midtones >= 12 && midGrays >= 3 && meanSat < 0.25 && maxBin <= 11 && !textOnFlat(px)
        return colorful || smoothGray
    }

    /**
     * Light text on a mid-gray flat background (Telegram dark-mode bubbles, luma ~44 counts as a midtone):
     * >= TEXT_FLAT samples within +-6 levels of one value and a luma range >= TEXT_RANGE. Such cells passed
     * smoothGray, and dilation chained a paragraph's lines into the photo next to it (phone, 6 Dec 2026).
     * B&W photo cells rarely have both (1% of them on the same screens, vs 90% of the text cells).
     */
    private fun textOnFlat(px: IntArray): Boolean {
        val l = IntArray(px.size)
        var lo = 255; var hi = 0
        for (k in px.indices) {
            val p = px[k]
            l[k] = (299 * ((p shr 16) and 0xFF) + 587 * ((p shr 8) and 0xFF) + 114 * (p and 0xFF)) / 1000
            lo = min(lo, l[k]); hi = max(hi, l[k])
        }
        if (hi - lo < TEXT_RANGE) return false
        for (a in l) {
            var near = 0
            for (b in l) if (abs(a - b) <= 6) near++
            if (near >= TEXT_FLAT) return true
        }
        return false
    }

    /**
     * Dark photo texture (night, dim rooms, stage shots): mean luma < DARK_MEAN, nothing light (no text or
     * icons, < DARK_MAX) and >= DARK_LEVELS distinct fine luma levels (dark-mode UI is one flat colour).
     * Dark cells count as photo cells, splitting included: dark grid photos need them to be cut apart.
     */
    private fun isDarkCell(px: IntArray): Boolean {
        var bits = 0L; var sum = 0
        for (p in px) {
            val l = (299 * ((p shr 16) and 0xFF) + 587 * ((p shr 8) and 0xFF) + 114 * (p and 0xFF)) / 1000
            if (l >= DARK_MAX) return false
            sum += l
            bits = bits or (1L shl (l shr 1))
        }
        return sum < DARK_MEAN * px.size && java.lang.Long.bitCount(bits) >= DARK_LEVELS
    }
}
