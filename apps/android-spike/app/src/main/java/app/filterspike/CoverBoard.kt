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
 * It also learns from the boxes what no scroll event tells:
 * - *Cut photos.* A photo that goes on beyond the visible part is covered as it comes in, not only at the next scan. The screen's edge is known ([Ask.openBottom]); where an
 *   app's own bar cuts, a photo's edge stays at one place on the screen while the rest of it moves ([floor], [ceiling]).
 * - *What does not scroll.* The same picture at the same place although the content went on (a player above a list) is not moved with the content any more.
 *
 * Boxes are kept in content coordinates (screen + scroll offset); [CoverGlide] brings them to the screen. Pure (no android.*), main thread only.
 *
 * [alike]: two covers show the same picture.
 */
class CoverBoard<C : Any>(private val alike: (C, C) -> Boolean = { _, _ -> false }) {
    /** A cover that a scan asks for: [rect] is (left, top, right, bottom) on the screen of its frame. [openTop] / [openBottom]: the photo went on beyond the visible part there. */
    class Ask<C>(val cover: C, val rect: IntArray, val openTop: Boolean = false, val openBottom: Boolean = false)

    class Piece<C>(var cover: C, internal val box: FloatArray, internal var seen: IntArray, internal var seenAt: Float) {
        /** What is drawn, content coordinates: [box], or still on the way back to it. */
        internal val shown = box.copyOf()
        /** How far off each edge of [box] may be, px: [put]'s wobble when it was measured. */
        internal val doubt = FloatArray(4)
        internal var openTop = false
        internal var openBottom = false
        /** The scroll offset [openTop] and [openBottom] were seen at. */
        internal var openAt = 0f
        /** It stands on the screen while the content scrolls: [box] is where it was at the offset [fixedAt], and stays there. */
        var fixed = false; internal set
        internal var fixedAt = 0f
        internal var goneAt = Double.NaN
        /** On the screen at the last [frame]. */
        var left = 0f; internal set
        var top = 0f; internal set
        var right = 0f; internal set
        var bottom = 0f; internal set
        /** Where the photo itself is on the screen, without the room for a wrong guess. */
        var photoTop = 0f; internal set
        var photoBottom = 0f; internal set
        /** 1 = opaque. Less only while a cover that is not needed any more fades out. */
        var alpha = 1f; internal set
        val leaving get() = !goneAt.isNaN()
    }

    private val list = ArrayList<Piece<C>>()
    /** In drawing order: the leaving ones first. */
    val pieces: List<Piece<C>> get() = list
    private var lastAt = Double.NaN
    /** Where the app's own bars cut photos, y on the screen; -1 = not seen yet. */
    private var ceiling = -1
    private var floor = -1

    /**
     * The covers of a scan whose frame was taken at scroll offset [anchor]. [wobble]: how far off a box may be only because the content was moving when it was measured, px;
     * 0 = the screen stood still and the boxes are exact. [soft]: covers that are not asked for again fade out.
     */
    fun put(asks: List<Ask<C>>, anchor: Float, wobble: Float, now: Double, soft: Boolean) {
        if (now - lastAt > 50) lastAt = now      // no frames were drawn for a while: the way starts here
        val free = list.toMutableList()
        val next = ArrayList<Piece<C>>()
        for (a in asks.sortedByDescending { area(it.rect) }) {
            val still = free.firstOrNull { stands(it, a, anchor) }
            if (still != null) { free.remove(still); stand(still, a, anchor); next += still; continue }
            val box = floatArrayOf(a.rect[0].toFloat(), a.rect[1] + anchor, a.rect[2].toFloat(), a.rect[3] + anchor)
            val old = free.filter { !it.fixed && same(it.box, box) }.maxByOrNull { overlap(it.box, box) }
            val p = if (old == null) Piece(a.cover, box, a.rect, anchor).also { it.doubt.fill(wobble) } else {
                free.remove(old)
                learnBars(old, a.rect, anchor, wobble)
                if (!near(old.seen, a.rect, SAME_PLACE_PX)) { old.seen = a.rect; old.seenAt = anchor }
                old.also { it.cover = a.cover; it.goneAt = Double.NaN; it.alpha = 1f; settle(it, box, wobble) }
            }
            p.openTop = a.openTop || ceiling >= 0 && abs(a.rect[1] - ceiling) <= BAR_PX
            p.openBottom = a.openBottom || floor >= 0 && abs(a.rect[3] - floor) <= BAR_PX
            p.openAt = anchor
            // Where something cuts the photo, the box says nothing about the photo.
            if (p.openTop) p.doubt[1] = UNKNOWN
            if (p.openBottom) p.doubt[3] = UNKNOWN
            // Outwards at once.
            p.shown[0] = min(p.shown[0], p.box[0]); p.shown[1] = min(p.shown[1], p.box[1])
            p.shown[2] = max(p.shown[2], p.box[2]); p.shown[3] = max(p.shown[3], p.box[3])
            next += p
        }
        // Not asked for again: gone under a new cover, or fading.
        val left = if (!soft) emptyList() else free.filter { o -> o.fixed || next.none { same(it.box, o.box) } }
        for (o in left) if (!o.leaving) { o.goneAt = now; o.openTop = false; o.openBottom = false }
        list.clear(); list += left; list += next
    }

    /** Everything goes at once: the screen is another one. */
    fun clear() { list.clear(); lastAt = Double.NaN; ceiling = -1; floor = -1 }

    /** The better of two measurements, edge by edge: the new one if it is at least as exact, or if it is farther away than both can be wrong (more of the photo came in). */
    private fun settle(p: Piece<C>, seen: FloatArray, wobble: Float) {
        for (i in 0..3) {
            val d = abs(seen[i] - p.box[i])
            if (d <= STILL_PX && p.doubt[i] <= wobble) continue
            if (wobble > p.doubt[i] && d <= wobble + p.doubt[i] + NOISE_PX) continue
            p.box[i] = seen[i]; p.doubt[i] = wobble
        }
    }

    /** [a] is where [p] was on the screen although the content went on, and it is the same picture: it does not scroll. */
    private fun stands(p: Piece<C>, a: Ask<C>, anchor: Float): Boolean =
        if (p.fixed) near(p.seen, a.rect, FIXED_PX) else abs(anchor - p.seenAt) >= WENT_ON_PX && near(p.seen, a.rect, SAME_PLACE_PX) && alike(p.cover, a.cover)

    private fun stand(p: Piece<C>, a: Ask<C>, anchor: Float) {
        p.cover = a.cover; p.goneAt = Double.NaN; p.alpha = 1f
        p.fixed = true; p.fixedAt = anchor
        p.seen = a.rect; p.seenAt = anchor
        p.openTop = false; p.openBottom = false; p.doubt.fill(0f)
        for (i in 0..3) { p.box[i] = a.rect[i] + if (i % 2 == 1) anchor else 0f; p.shown[i] = p.box[i] }
    }

    /** One edge of a photo stayed at its place on the screen while the other went with the content: a bar cuts it there. */
    private fun learnBars(p: Piece<C>, rect: IntArray, anchor: Float, wobble: Float) {
        val went = anchor - p.seenAt
        if (abs(went) < BAR_WENT_PX) return
        val tol = wobble + NOISE_PX
        val topWent = abs(p.seen[1] - went - rect[1]) <= tol; val bottomWent = abs(p.seen[3] - went - rect[3]) <= tol
        if (topWent && abs(p.seen[3] - rect[3]) <= BAR_PX) floor = rect[3]
        if (bottomWent && abs(p.seen[1] - rect[1]) <= BAR_PX) ceiling = rect[1]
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
            p.left = p.shown[0]; p.right = p.shown[2]
            if (p.fixed) {
                p.top = p.shown[1] - p.fixedAt; p.bottom = p.shown[3] - p.fixedAt
                p.photoTop = p.top; p.photoBottom = p.bottom
                continue
            }
            // More of a photo that was cut has come in since: it is covered too, up to the height photos have.
            val room = max(0f, (p.box[2] - p.box[0]) * TALLEST - (p.box[3] - p.box[1]))
            val moved = glide.middle - p.openAt
            val more = if (p.openBottom && moved > 0) min(moved, room) else 0f
            val above = if (p.openTop && moved < 0) min(-moved, room) else 0f
            p.top = p.shown[1] - above - glide.top
            p.bottom = p.shown[3] + more - glide.bottom
            p.photoTop = p.box[1] - above - glide.middle; p.photoBottom = p.box[3] + more - glide.middle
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

        /** A bar's edge is sharp: a photo is cut there at the same row every time. */
        private const val BAR_PX = 3
        /** ... seen when the content went on by this much between two scans. */
        private const val BAR_WENT_PX = 24f
        /** A picture that is still here after the content went on by [WENT_ON_PX] does not scroll. */
        private const val WENT_ON_PX = 64f
        private const val SAME_PLACE_PX = 8
        private const val FIXED_PX = 14

        private fun area(r: IntArray) = (r[2] - r[0]).toLong() * (r[3] - r[1])
        private fun near(a: IntArray, b: IntArray, tol: Int) = (0..3).all { abs(a[it] - b[it]) <= tol }
        private fun overlap(a: FloatArray, b: FloatArray): Float =
            max(0f, min(a[2], b[2]) - max(a[0], b[0])) * max(0f, min(a[3], b[3]) - max(a[1], b[1]))
        private fun size(a: FloatArray) = (a[2] - a[0]) * (a[3] - a[1])
        /** The same photo, give or take the finder's cut ([CoverHold.samePhoto], here with fractions of a pixel). */
        private fun same(a: FloatArray, b: FloatArray): Boolean = 2 * overlap(a, b) >= min(size(a), size(b)) && overlap(a, b) > 0
    }
}
