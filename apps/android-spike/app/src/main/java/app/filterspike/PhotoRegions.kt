package app.filterspike

import android.graphics.Bitmap
import android.graphics.Rect
import kotlin.math.ceil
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
 * Mirrors tools/photo_regions.py; keep the constants and logic identical.
 */
object PhotoRegions {

    const val SAMPLE = 8          // sample every 8th screen pixel (nearest: keeps text crisp)
    const val CELL = 4            // a cell is 4x4 samples = 32x32 screen px
    private const val MIN_CELLS_W = 4   // smaller than 4x4 cells (128px): icons, avatars, UI strips
    private const val MIN_CELLS_H = 4
    private const val MIN_CELL_COUNT = 6
    private const val MERGE_GAP = 1
    const val MIN_SCALE = 0.6f    // objects should reach the model at >= 0.6x
    const val MAX_TILES = 4       // per screen; beyond that tiles grow and the scale drops (6 cost ~780ms on Instagram)
    private const val TILE_OVERLAP = 0.15f

    /** Photo regions inside [content] (bitmap coordinates), in bitmap coordinates. */
    fun find(bmp: Bitmap, content: Rect): List<Rect> {
        if (content.width() < SAMPLE * CELL || content.height() < SAMPLE * CELL) return emptyList()
        val sw = content.width() / SAMPLE
        val sh = content.height() / SAMPLE
        val gw = sw / CELL
        val gh = sh / CELL

        // Nearest-neighbour sampling, one row at a time (avoids reading the whole bitmap).
        val row = IntArray(content.width())
        val samples = IntArray(sw * sh)
        for (y in 0 until sh) {
            bmp.getPixels(row, 0, content.width(), content.left, content.top + y * SAMPLE, content.width(), 1)
            for (x in 0 until sw) samples[y * sw + x] = row[x * SAMPLE]
        }

        val mask = BooleanArray(gw * gh)
        val cell = IntArray(CELL * CELL)
        for (cy in 0 until gh) for (cx in 0 until gw) {
            var k = 0
            for (dy in 0 until CELL) for (dx in 0 until CELL) {
                cell[k++] = samples[(cy * CELL + dy) * sw + cx * CELL + dx]
            }
            mask[cy * gw + cx] = isPhotoCell(cell)
        }

        // Dilate by one cell so flat areas inside a photo (sky, walls) don't split it.
        val dil = mask.copyOf()
        for (y in 0 until gh) for (x in 0 until gw) {
            if (!mask[y * gw + x]) continue
            if (y > 0) dil[(y - 1) * gw + x] = true
            if (y < gh - 1) dil[(y + 1) * gw + x] = true
            if (x > 0) dil[y * gw + x - 1] = true
            if (x < gw - 1) dil[y * gw + x + 1] = true
        }

        // 4-connected components -> boxes in cells (counting only original photo cells).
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
                if (mask[i]) n++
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
        return boxes.map { b ->
            Rect(
                content.left + b[0] * px, content.top + b[1] * px,
                min(content.right, content.left + b[2] * px), min(content.bottom, content.top + b[3] * px)
            )
        }
    }

    /**
     * Colorful texture, or smooth mid-tones (black & white photos are smooth, not textured;
     * text is nearly all black or white). Text and flat UI fail both.
     */
    private fun isPhotoCell(px: IntArray): Boolean {
        val colorBits = LongArray(8)     // 512 bins: 3 bits per channel
        var grayBits = 0                 // 16 luma levels
        var sum = 0.0; var sumSq = 0.0; var sat = 0.0
        var midtones = 0
        for (p in px) {
            val r = (p shr 16) and 0xFF; val g = (p shr 8) and 0xFF; val b = p and 0xFF
            val luma = (299 * r + 587 * g + 114 * b) / 1000
            sum += luma; sumSq += luma.toDouble() * luma
            sat += (max(r, max(g, b)) - min(r, min(g, b))) / 255.0
            val bin = ((r shr 5) shl 6) or ((g shr 5) shl 3) or (b shr 5)
            colorBits[bin shr 6] = colorBits[bin shr 6] or (1L shl (bin and 63))
            grayBits = grayBits or (1 shl (luma shr 4))
            if (luma in 41..214) midtones++
        }
        val n = px.size
        val mean = sum / n
        val lstd = sqrt(max(0.0, sumSq / n - mean * mean))
        val colors = colorBits.sumOf { java.lang.Long.bitCount(it) }
        val grays = Integer.bitCount(grayBits)
        val colorful = colors >= 5 && sat / n > 0.08 && lstd > 6
        val smoothGray = midtones >= 12 && grays >= 3
        return colorful || smoothGray
    }

    /**
     * Splits each region into overlapping tiles no larger than 320/MIN_SCALE px, growing the
     * tile size until the total fits [maxTiles]. Returns the tiles and the scale they give.
     * Every region gives at least one tile, so with more regions than [maxTiles] only the
     * largest ones are tiled. (Without that cap the loop never ended: a home screen full of
     * icons hung the scan and left the veil up.)
     */
    fun tiles(regions: List<Rect>, maxTiles: Int = MAX_TILES): Pair<List<Rect>, Float> {
        val regions = regions.sortedByDescending { it.width().toLong() * it.height() }.take(maxTiles)
        if (regions.isEmpty()) return emptyList<Rect>() to 1f
        var side = Detector.SIZE / MIN_SCALE
        while (true) {
            val out = ArrayList<Rect>()
            for (r in regions) {
                val w = r.width().toFloat(); val h = r.height().toFloat()
                val nx = max(1, ceil(w / side).toInt()); val ny = max(1, ceil(h / side).toInt())
                val tw = if (nx > 1) min(w, w / nx * (1 + TILE_OVERLAP)) else w
                val th = if (ny > 1) min(h, h / ny * (1 + TILE_OVERLAP)) else h
                for (j in 0 until ny) for (i in 0 until nx) {
                    val tx = r.left + (w - tw) * (if (nx > 1) i / (nx - 1f) else 0f)
                    val ty = r.top + (h - th) * (if (ny > 1) j / (ny - 1f) else 0f)
                    out += Rect(tx.toInt(), ty.toInt(), (tx + tw).toInt(), (ty + th).toInt())
                }
            }
            if (out.size <= maxTiles) return out to Detector.SIZE / side
            side *= 1.25f
        }
    }
}
