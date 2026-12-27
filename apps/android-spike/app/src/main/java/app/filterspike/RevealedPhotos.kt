package app.filterspike

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * The photos that the user opened with the eye button, so that the same photo is not covered again on every visit (user, 26 Dec 2026).
 * In memory only, until the screen goes off.
 *
 * A photo is known again by its shape and its [Print], at any size: the small one in a chat and the same one on the whole screen. Measured on the locked test's pictures
 * (26 Dec 2026): a box that moved by 2 px 93%, another size 85%, a chat with round corners and the hour on it 85%; of 14 million pairs of pictures 39 were taken for the same
 * one, and 32 of these were the same picture twice. [ScoreCache]'s thumbnail cannot do this: it takes single points, and 2 px change them (4% known again).
 * Cut by the edge of the screen a photo does not match, so it stays covered until it is whole. Used by the scan's thread and by the main thread.
 */
class RevealedPhotos(private val capacity: Int = 64) {

    /** What a photo on the screen looks like: its size there and the mean colour of each of [T] x [T] cells (RGB bytes, [cells]). */
    class Print(val w: Int, val h: Int, val cells: ByteArray) {
        /** How far its cells are from one colour, without the [DROPPED] farthest: near 0 for a black frame or a page with a few words, which look like every other one. */
        val content: Float by lazy(LazyThreadSafetyMode.PUBLICATION) {
            val far = IntArray(T * T)
            val one = IntArray(T * T)
            for (ch in 0..2) {
                for (i in one.indices) one[i] = cells[3 * i + ch].toInt() and 0xFF
                val middle = one.sortedArray()[T * T / 2]
                for (i in far.indices) far[i] = max(far[i], abs(one[i] - middle))
            }
            meanOfNearest(far)
        }
    }

    private val open = ArrayDeque<Print>()

    val isEmpty: Boolean @Synchronized get() = open.isEmpty()

    @Synchronized
    fun add(p: Print) {
        open.removeAll { same(it, p) }
        open.addFirst(p)
        while (open.size > capacity) open.removeLast()
    }

    @Synchronized
    fun remove(p: Print) { open.removeAll { it === p || same(it, p) } }

    @Synchronized
    fun has(p: Print): Boolean = open.any { same(it, p) }

    @Synchronized
    fun clear() = open.clear()

    companion object {
        /** Cells in a row of a [Print]. */
        const val T = 16
        /** The photo is drawn at this size first and every cell is the mean of its part, so single pixels do not matter. */
        const val DRAWN = 128
        /** Cells that may differ freely: the hour on a chat's photo, round corners, a small button. */
        private const val DROPPED = 20
        private const val MEAN_TOL = 7f
        private const val CELL_TOL = 40
        /** The mean difference is at most this part of [Print.content]: pictures without much in them must be nearly equal. */
        private const val CONTENT_TOL = 0.15f
        private const val SHAPE_TOL = 0.04
        private const val SCENE_TOL = 18f
        private const val SCENE_CONTENT_TOL = 0.4f

        internal fun same(a: Print, b: Print): Boolean {
            if (abs(a.w.toDouble() * b.h - b.w.toDouble() * a.h) > SHAPE_TOL * max(a.w.toDouble() * b.h, b.w.toDouble() * a.h)) return false
            val d = far(a, b)
            val mean = meanOfNearest(d)   // sorts d
            return d[T * T - 1 - DROPPED] <= CELL_TOL && mean <= min(MEAN_TOL, CONTENT_TOL * min(a.content, b.content))
        }

        /**
         * The same scene, a moment later: a playing video too. Much looser than [same], so only for two pictures at one place on the screen ([CoverBoard]).
         */
        fun sameScene(a: Print, b: Print): Boolean {
            if (abs(a.w.toDouble() * b.h - b.w.toDouble() * a.h) > SHAPE_TOL * max(a.w.toDouble() * b.h, b.w.toDouble() * a.h)) return false
            return meanOfNearest(far(a, b)) <= min(SCENE_TOL, SCENE_CONTENT_TOL * min(a.content, b.content))
        }

        /** How far each cell of [a] is from the same cell of [b]. */
        private fun far(a: Print, b: Print) = IntArray(T * T) { i ->
            var m = 0
            for (ch in 0..2) m = max(m, abs((a.cells[3 * i + ch].toInt() and 0xFF) - (b.cells[3 * i + ch].toInt() and 0xFF)))
            m
        }

        /** Sorts [d]; its mean without the [DROPPED] largest. */
        private fun meanOfNearest(d: IntArray): Float {
            d.sort()
            var sum = 0
            for (i in 0 until d.size - DROPPED) sum += d[i]
            return sum.toFloat() / (d.size - DROPPED)
        }

        /** The cells of a photo that was drawn at [DRAWN] x [DRAWN] (ARGB). */
        fun cells(px: IntArray): ByteArray {
            val out = ByteArray(3 * T * T)
            val s = DRAWN / T
            for (cy in 0 until T) for (cx in 0 until T) {
                var r = 0; var g = 0; var b = 0
                for (y in cy * s until (cy + 1) * s) for (x in cx * s until (cx + 1) * s) {
                    val p = px[y * DRAWN + x]
                    r += (p shr 16) and 0xFF; g += (p shr 8) and 0xFF; b += p and 0xFF
                }
                val i = 3 * (cy * T + cx)
                out[i] = (r / (s * s)).toByte(); out[i + 1] = (g / (s * s)).toByte(); out[i + 2] = (b / (s * s)).toByte()
            }
            return out
        }

        /**
         * [now] is the photo of [before] (left, top, right, bottom in the content) with more of it on the screen: as wide, one edge where it was, the other one farther.
         * Nothing else counts, so that two neighbours which were found as one region never open each other.
         */
        fun isMoreOf(before: FloatArray, now: FloatArray): Boolean {
            val tol = 0.02f * (now[2] - now[0])
            if (abs(now[0] - before[0]) > tol || abs(now[2] - before[2]) > tol) return false
            val up = before[1] - now[1]
            val down = now[3] - before[3]
            return max(up, down) > tol && min(up, down) in -tol..tol
        }
    }
}

/** Makes the [RevealedPhotos.Print] of a photo in a captured frame (a fraction of a millisecond). Worker thread only: the buffers are shared. */
class PhotoPrinter {
    private val n = RevealedPhotos.DRAWN
    private val bmp = Bitmap.createBitmap(n, n, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(bmp)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val dst = Rect(0, 0, n, n)
    private val px = IntArray(n * n)

    fun print(src: Bitmap, photo: Rect): RevealedPhotos.Print {
        canvas.drawBitmap(src, photo, dst, paint)
        bmp.getPixels(px, 0, n, 0, 0, n, n)
        return RevealedPhotos.Print(photo.width(), photo.height(), RevealedPhotos.cells(px))
    }
}
