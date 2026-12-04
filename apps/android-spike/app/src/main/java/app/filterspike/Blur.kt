package app.filterspike

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import kotlin.math.roundToInt

/**
 * Heavy blur for covers, computed from the screenshot we already took (no compositor blur:
 * cross-window blur-behind looked washed-out and is off on many devices).
 *
 * The region is area-averaged down to a few cells ([CELLS] on the short side), box-blurred,
 * partly desaturated and tinted toward the cover colour. The overlay draws the tiny bitmap scaled
 * up with bilinear filtering, which reads as a strong, smooth blur. At ~8 cells across a photo no
 * body shape survives, only soft colour fields, so this is as safe as an opaque cover while
 * keeping the screen calm and in its own colours.
 */
object Blur {
    /** Cells on the short side of the region. Lower = stronger. */
    const val CELLS = 8
    /** The scroll curtain (a blurred copy of the whole last frame) is coarser still. */
    const val SCREEN_CELLS = 6
    private const val MAX_CELLS = 24
    /** Area-averaging oversample before the box blur (draws at 4x, averages 4x4 blocks). */
    private const val OVER = 4
    // 0.55 / 0.30 looked like the old grey box on the phone (4 Dec): keep most of the colour.
    private const val DESATURATE = 0.15f
    private const val TINT = 0.08f

    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)

    /** Blurred copy of [region] (bitmap coordinates) of [src], or null if the region is empty. */
    fun of(src: Bitmap, region: Rect, tint: Int, cells: Int = CELLS): Bitmap? {
        val r = Rect(region)
        if (!r.intersect(0, 0, src.width, src.height) || r.width() < 2 || r.height() < 2) return null
        val short = minOf(r.width(), r.height()).toFloat()
        val w = (r.width() / short * cells).roundToInt().coerceIn(1, MAX_CELLS)
        val h = (r.height() / short * cells).roundToInt().coerceIn(1, MAX_CELLS)

        // Step 1: bilinear draw at OVER x the target size, then average OVER x OVER blocks.
        // (A single bilinear draw straight to 8 px samples only a few source pixels: it aliases.)
        val big = Bitmap.createBitmap(w * OVER, h * OVER, Bitmap.Config.ARGB_8888)
        Canvas(big).drawBitmap(src, r, Rect(0, 0, big.width, big.height), paint)
        val bp = IntArray(big.width * big.height)
        big.getPixels(bp, 0, big.width, 0, 0, big.width, big.height)
        big.recycle()
        val rr = FloatArray(w * h); val gg = FloatArray(w * h); val bb = FloatArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            var sr = 0; var sg = 0; var sb = 0
            for (dy in 0 until OVER) for (dx in 0 until OVER) {
                val p = bp[(y * OVER + dy) * big.width + x * OVER + dx]
                sr += (p shr 16) and 0xFF; sg += (p shr 8) and 0xFF; sb += p and 0xFF
            }
            val n = (OVER * OVER).toFloat()
            val i = y * w + x
            rr[i] = sr / n; gg[i] = sg / n; bb[i] = sb / n
        }

        // Step 2: two 3x3 box-blur passes (edges clamped): no hard cell borders survive.
        repeat(2) { box(rr, w, h); box(gg, w, h); box(bb, w, h) }

        // Step 3: desaturate and tint toward the cover colour, so the cover reads as "hidden".
        val tr = (tint shr 16) and 0xFF; val tg = (tint shr 8) and 0xFF; val tb = tint and 0xFF
        val out = IntArray(w * h)
        for (i in out.indices) {
            val lum = 0.299f * rr[i] + 0.587f * gg[i] + 0.114f * bb[i]
            fun mix(c: Float, t: Int): Int {
                val d = c + (lum - c) * DESATURATE
                return (d + (t - d) * TINT).roundToInt().coerceIn(0, 255)
            }
            out[i] = (0xFF shl 24) or (mix(rr[i], tr) shl 16) or (mix(gg[i], tg) shl 8) or mix(bb[i], tb)
        }
        return Bitmap.createBitmap(out, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun box(a: FloatArray, w: Int, h: Int) {
        val t = a.copyOf()
        for (y in 0 until h) for (x in 0 until w) {
            var s = 0f
            for (dy in -1..1) for (dx in -1..1) {
                s += t[(y + dy).coerceIn(0, h - 1) * w + (x + dx).coerceIn(0, w - 1)]
            }
            a[y * w + x] = s / 9f
        }
    }
}
