package app.filterspike

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import kotlin.math.abs

/**
 * Remembers classifier scores per photo so a short scroll does not classify the same photos again.
 * Key: the region size (within [SIZE_TOL] px) and a 16x16 RGB thumbnail that must match almost
 * exactly (mean difference <= [MEAN_TOL], every value within [MAX_TOL] levels). A photo cut by the
 * screen edge differs from its full version and is simply classified again; two different photos
 * of the same size never share a 16x16 thumbnail at this tolerance, so a hit cannot uncover an
 * unchecked photo. One worker thread only. Clear it whenever the model changes.
 */
class ScoreCache(private val capacity: Int = 64) {

    private class Entry(val w: Int, val h: Int, val thumb: ByteArray, val scores: Modesty.Scores)

    private val entries = ArrayDeque<Entry>()
    private val thumbBmp = Bitmap.createBitmap(T, T, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(thumbBmp)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val px = IntArray(T * T)
    private val dst = Rect(0, 0, T, T)
    var hits = 0; private set
    var misses = 0; private set

    /** The thumbnail of [region] in [src] (bitmap coordinates). */
    fun thumb(src: Bitmap, region: Rect): ByteArray {
        canvas.drawBitmap(src, region, dst, paint)
        thumbBmp.getPixels(px, 0, T, 0, 0, T, T)
        val out = ByteArray(3 * T * T)
        for (i in px.indices) {
            val p = px[i]
            out[3 * i] = (p shr 16).toByte(); out[3 * i + 1] = (p shr 8).toByte(); out[3 * i + 2] = p.toByte()
        }
        return out
    }

    /** 64-bit average hash of a [thumb] (diagnostics only, 18 Dec 2026): 16x16 -> 8x8 luma, one bit per cell above the mean. */
    fun ahash(thumb: ByteArray): Long {
        val g = IntArray(64)
        for (y in 0 until T) for (x in 0 until T) {
            val i = 3 * (y * T + x)
            val l = (299 * (thumb[i].toInt() and 0xFF) + 587 * (thumb[i + 1].toInt() and 0xFF) + 114 * (thumb[i + 2].toInt() and 0xFF)) / 1000
            g[(y / 2) * 8 + x / 2] += l
        }
        val mean = g.sum() / 64
        var h = 0L
        for (i in 0 until 64) if (g[i] > mean) h = h or (1L shl i)
        return h
    }

    fun get(region: Rect, thumb: ByteArray): Modesty.Scores? {
        val it = entries.iterator()
        while (it.hasNext()) {
            val e = it.next()
            if (abs(e.w - region.width()) <= SIZE_TOL && abs(e.h - region.height()) <= SIZE_TOL && same(e.thumb, thumb)) {
                it.remove(); entries.addFirst(e)          // most recently used first
                hits++
                return e.scores
            }
        }
        misses++
        return null
    }

    /** The scores of a photo that was just classified (the home screen's "checked today" counts these). */
    fun put(region: Rect, thumb: ByteArray, scores: Modesty.Scores) {
        Stats.photoChecked()
        entries.addFirst(Entry(region.width(), region.height(), thumb, scores))
        while (entries.size > capacity) entries.removeLast()
    }

    /** [now] stands for [old] from here on: the face check answered after the photo was covered. */
    fun replace(old: Modesty.Scores, now: Modesty.Scores) {
        for (i in entries.indices) entries[i].let { if (it.scores === old) entries[i] = Entry(it.w, it.h, it.thumb, now) }
    }

    fun clear() { entries.clear(); hits = 0; misses = 0 }

    private fun same(a: ByteArray, b: ByteArray): Boolean {
        var sum = 0
        for (i in a.indices) {
            val d = abs((a[i].toInt() and 0xFF) - (b[i].toInt() and 0xFF))
            if (d > MAX_TOL) return false
            sum += d
        }
        return sum <= MEAN_TOL * a.size
    }

    companion object {
        const val T = 16
        const val SIZE_TOL = 2
        const val MEAN_TOL = 2
        const val MAX_TOL = 16
    }
}
