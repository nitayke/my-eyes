package app.filterspike

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * The covers as they are drawn, from one scan to the next (27 Dec 2026). A scan finds the same photo a few pixels off, cut, or not at all, and simply putting its boxes
 * in place of the old ones made every cover twitch about three times a second while scrolling. Here a cover keeps its identity: a new box of the same photo only moves the
 * edges that really changed, outwards at once and inwards softly, and a cover that a scan takes back fades out instead of vanishing.
 *
 * Boxes are kept in content coordinates (screen + scroll offset); [CoverGlide] brings them to the screen. Pure (no android.*), main thread only.
 */
class CoverBoard<C : Any> {
    /** A cover that a scan asks for: [rect] is (left, top, right, bottom) on the screen of its frame. [openTop] / [openBottom]: the photo went on beyond the visible part there. */
    class Ask<C>(val cover: C, val rect: IntArray, val openTop: Boolean = false, val openBottom: Boolean = false)

    class Piece<C>(var cover: C, internal val box: FloatArray) {
        /** What is drawn, content coordinates: [box], or still on the way back to it. */
        internal val shown = box.copyOf()
        /** How far off each edge of [box] may be, px: [put]'s wobble when it was measured. */
        internal val doubt = FloatArray(4)
        internal var openTop = false
        internal var openBottom = false
        /** The scroll offset [openTop] and [openBottom] were seen at. */
        internal var openAt = 0f
        internal var goneAt = Double.NaN
        /** On the screen at the last [frame]. */
        var left = 0f; internal set
        var top = 0f; internal set
        var right = 0f; internal set
        var bottom = 0f; internal set
        /** 1 = opaque. Less only while a cover that is not needed any more fades out. */
        var alpha = 1f; internal set
        val leaving get() = !goneAt.isNaN()
    }

    private val list = ArrayList<Piece<C>>()
    /** In drawing order: the leaving ones first. */
    val pieces: List<Piece<C>> get() = list
    private var lastAt = Double.NaN

    /**
     * The covers of a scan whose frame was taken at scroll offset [anchor]. [wobble]: how far off a box may be only because the content was moving when it was measured, px;
     * 0 = the screen stood still and the boxes are exact. [soft]: covers that are not asked for again fade out.
     */
    fun put(asks: List<Ask<C>>, anchor: Float, wobble: Float, now: Double, soft: Boolean) {
        if (now - lastAt > 50) lastAt = now      // no frames were drawn for a while: the way starts here
        val free = list.toMutableList()
        val next = ArrayList<Piece<C>>()
        for (a in asks.sortedByDescending { area(it.rect) }) {
            val box = floatArrayOf(a.rect[0].toFloat(), a.rect[1] + anchor, a.rect[2].toFloat(), a.rect[3] + anchor)
            val old = free.filter { same(it.box, box) }.maxByOrNull { overlap(it.box, box) }
            val p = if (old == null) Piece(a.cover, box).also { it.doubt.fill(wobble) } else {
                free.remove(old)
                old.also { it.cover = a.cover; it.goneAt = Double.NaN; it.alpha = 1f; settle(it, box, wobble) }
            }
            // Where the screen cuts the photo, the box says nothing about the photo.
            if (a.openTop) p.doubt[1] = UNKNOWN
            if (a.openBottom) p.doubt[3] = UNKNOWN
            // Outwards at once.
            p.shown[0] = min(p.shown[0], p.box[0]); p.shown[1] = min(p.shown[1], p.box[1])
            p.shown[2] = max(p.shown[2], p.box[2]); p.shown[3] = max(p.shown[3], p.box[3])
            p.openTop = a.openTop; p.openBottom = a.openBottom; p.openAt = anchor
            next += p
        }
        // Not asked for again: gone under a new cover, or fading.
        val left = if (!soft) emptyList() else free.filter { o -> next.none { same(it.box, o.box) } }
        for (o in left) if (!o.leaving) { o.goneAt = now; o.openTop = false; o.openBottom = false }
        list.clear(); list += left; list += next
    }

    /** Everything goes at once: the screen is another one. */
    fun clear() { list.clear(); lastAt = Double.NaN }

    /** The better of two measurements, edge by edge: the new one if it is at least as exact, or if it is farther away than both can be wrong (more of the photo came in). */
    private fun settle(p: Piece<C>, seen: FloatArray, wobble: Float) {
        for (i in 0..3) {
            val d = abs(seen[i] - p.box[i])
            if (d <= STILL_PX && p.doubt[i] <= wobble) continue
            if (wobble > p.doubt[i] && d <= wobble + p.doubt[i] + NOISE_PX) continue
            p.box[i] = seen[i]; p.doubt[i] = wobble
        }
    }

    /** Places every cover on the screen for the frame at [now]. True while something is still on its way. */
    fun frame(now: Double, glide: CoverGlide): Boolean {
        val dt = if (lastAt.isNaN()) 0.0 else (now - lastAt).coerceIn(0.0, 100.0)
        lastAt = now
        val step = 1 - exp(-dt / CoverGlide.EASE_MS).toFloat()
        var busy = false
        val it = list.iterator()
        while (it.hasNext()) {
            val p = it.next()
            for (i in 0..3) {
                val d = p.box[i] - p.shown[i]
                if (d > -DONE_PX && d < DONE_PX) p.shown[i] = p.box[i] else { p.shown[i] += d * step; busy = true }
            }
            if (p.leaving) {
                p.alpha = (1 - (now - p.goneAt) / FADE_MS).toFloat()
                if (p.alpha <= 0f) { it.remove(); continue }
                busy = true
            }
            // More of a photo that was cut by the edge of the screen has come in since: it is covered too, up to the height photos have.
            val room = max(0f, (p.box[2] - p.box[0]) * TALLEST - (p.box[3] - p.box[1]))
            val moved = glide.middle - p.openAt
            val more = if (p.openBottom && moved > 0) min(moved, room) else 0f
            val above = if (p.openTop && moved < 0) min(-moved, room) else 0f
            p.left = p.shown[0]; p.right = p.shown[2]
            p.top = p.shown[1] - above - glide.top
            p.bottom = p.shown[3] + more - glide.bottom
        }
        return busy
    }

    companion object {
        /** An edge that is off by this is where it was. */
        private const val STILL_PX = 2f
        /** The finder puts the edge of the same photo a few px to and fro. */
        private const val NOISE_PX = 6f
        private const val UNKNOWN = 1e9f
        private const val DONE_PX = 0.5f
        /** A cover that a scan took back is gone after this. */
        const val FADE_MS = 140.0
        /** Height of a photo that is still coming in, as a share of its width, at most: the 4:5 of the feeds. */
        private const val TALLEST = 1.25f

        private fun area(r: IntArray) = (r[2] - r[0]).toLong() * (r[3] - r[1])
        private fun overlap(a: FloatArray, b: FloatArray): Float =
            max(0f, min(a[2], b[2]) - max(a[0], b[0])) * max(0f, min(a[3], b[3]) - max(a[1], b[1]))
        private fun size(a: FloatArray) = (a[2] - a[0]) * (a[3] - a[1])
        /** The same photo, give or take the finder's cut ([CoverHold.samePhoto], here with fractions of a pixel). */
        private fun same(a: FloatArray, b: FloatArray): Boolean = 2 * overlap(a, b) >= min(size(a), size(b)) && overlap(a, b) > 0
    }
}
