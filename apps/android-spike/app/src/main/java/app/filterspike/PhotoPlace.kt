package app.filterspike

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Where is a remembered photo now, and does it explain what the finder found? (phone log, 24 Dec 2026)
 *
 * Two causes made covers come and go although the photos did not change:
 *  - the finder returned two photos side by side as two regions in one scan and as one wide region in the next, and the wide
 *    one scores below both: the photos already classified whole now answer for such a region ([explained]);
 *  - in a carousel every sideways step gave the model another cut of the same photo: a remembered photo is now looked for
 *    along the scroll ([find]), and a narrow strip at the side edge is not judged for clothing ([isSideStrip]).
 *
 * Pixels decide in every case; the scroll distance only says where to look. Pure (no android.*) so it runs in JVM unit tests.
 * Rects are IntArray(left, top, right, bottom) in bitmap coordinates; [raw] pixels are 0xAABBGGRR, like `PhotoRegions.readPixels`.
 */
object PhotoPlace {
    /** Sample spacing in screen px. */
    const val STEP = 16
    const val MIN_SAMPLES = 24
    /** Same photo after a scroll: small differences from resampling and video frames. */
    const val MEAN_DIFF = 14
    const val BAD_DIFF = 60
    /** How far from the reported scroll distance to look: events come ~100 ms apart, and a fast swipe moves ~300 px in that time. */
    const val SEARCH_PX = 320
    /** A photo that shows less than this (along the scroll) is not looked for: a sliver matches too easily. */
    const val MIN_VISIBLE_PX = 96
    /** Flat photos (mean deviation of the luma below this) look the same everywhere: never searched for. */
    const val MIN_TEXTURE = 10
    /** No rough place closer than this: the photo is not on screen, stop there. */
    const val ROUGH_DIFF = 30f
    /** Remembered photos answer for a region when they fill at least this share of it. */
    const val EXPLAINED = 0.8f
    /** Closer than this to the edge of the screen's content = cut by it. */
    const val EDGE_PX = 8
    /** A side strip: under a fifth of the screen's width, and at least twice as tall as wide. */
    const val STRIP_WIDTH = 0.2f
    const val STRIP_ASPECT = 2

    fun luma(p: Int): Int = (299 * (p and 0xFF) + 587 * ((p shr 8) and 0xFF) + 114 * ((p shr 16) and 0xFF)) / 1000

    /** The luma of [r] every [STEP] px, row by row, [gridW] samples in a row. */
    fun sample(raw: IntArray, w: Int, r: IntArray): ByteArray {
        val gw = gridW(r); val gh = max(1, (r[3] - r[1]) / STEP)
        val maxY = max(0, raw.size / w - 1)
        val maxX = max(0, w - 1)
        return ByteArray(gw * gh) { k ->
            val y = min(maxY, r[1] + k / gw * STEP + min(STEP / 2, max(0, r[3] - r[1] - 1)))
            val x = min(maxX, r[0] + k % gw * STEP + min(STEP / 2, max(0, r[2] - r[0] - 1)))
            luma(raw[y * w + x]).toByte()
        }
    }

    fun gridW(r: IntArray) = max(1, (r[2] - r[0]) / STEP)

    /**
     * Mean luma difference between the remembered [grid] of a photo and the pixels at [at] (its whole box, which may leave the
     * screen), over the part inside [window]; null when they are not the same pixels. [every]: use each n-th sample both ways.
     */
    fun diff(grid: ByteArray, gw: Int, raw: IntArray, w: Int, h: Int, at: IntArray, window: IntArray, every: Int = 1, strict: Boolean = true): Float? {
        val x0 = max(window[0], 0); val x1 = min(window[2], w)
        val y0 = max(window[1], 0); val y1 = min(window[3], h)
        var sum = 0; var n = 0; var bad = 0
        for (gy in 0 until grid.size / gw step every) {
            val y = at[1] + gy * STEP + STEP / 2
            if (y < y0 || y >= y1) continue
            for (gx in 0 until gw step every) {
                val x = at[0] + gx * STEP + STEP / 2
                if (x < x0 || x >= x1) continue
                val d = abs(luma(raw[y * w + x]) - (grid[gy * gw + gx].toInt() and 0xFF))
                sum += d; n++
                if (d > BAD_DIFF) bad++
            }
        }
        // Too few samples to tell (a sliver): not a match.
        if (n == 0) return null
        if (strict && (n < MIN_SAMPLES || sum > MEAN_DIFF * n || bad * 10 > n)) return null
        return sum.toFloat() / n
    }

    fun textured(grid: ByteArray): Boolean {
        val mean = grid.sumOf { it.toInt() and 0xFF } / grid.size
        return grid.sumOf { abs((it.toInt() and 0xFF) - mean) } >= MIN_TEXTURE * grid.size
    }

    /**
     * A remembered photo that moved, sideways with a carousel or up and down: [box] is where it should be without that move,
     * [expected] how far it moved by the scroll events (right / down = positive; roughly: they lag behind the frame, 64-260 px in
     * the log). Returns its whole box now, or null when its pixels are not there.
     */
    fun find(grid: ByteArray, gw: Int, raw: IntArray, w: Int, h: Int, box: IntArray, expected: Int, view: IntArray, sideways: Boolean): IntArray? {
        if (!textured(grid)) return null
        val a = if (sideways) 0 else 1
        fun at(s: Int) = box.copyOf().also { it[a] += s; it[a + 2] += s }
        fun shows(s: Int) = min(box[a + 2] + s, view[a + 2]) - max(box[a] + s, view[a]) >= min(MIN_VISIBLE_PX, box[a + 2] - box[a])
        fun best(shifts: IntProgression, every: Int, limit: Float): Int? {
            var b: Int? = null; var bd = limit
            for (s in shifts) {
                if (!shows(s)) continue
                val d = diff(grid, gw, raw, w, h, at(s), view, every, strict = false) ?: continue
                if (d < bd) { bd = d; b = s }
            }
            return b
        }
        // About 80 samples for each rough place: cheap, and the full comparison below decides.
        val every = max(1, sqrt(grid.size / 80f).toInt())
        val rough = best(expected - SEARCH_PX..expected + SEARCH_PX step STEP / 2, every, ROUGH_DIFF) ?: return null
        val s = best(rough - 6..rough + 6 step 2, max(1, every / 2), Float.MAX_VALUE) ?: return null
        return at(s).takeIf { diff(grid, gw, raw, w, h, it, view) != null }
    }

    /**
     * The remembered photos that answer for [region] (indices into [photos], newest first: their boxes on screen now), or empty
     * when they fill less than [EXPLAINED] of it. Two boxes of the same photo count once.
     */
    fun explained(region: IntArray, photos: List<IntArray>): List<Int> {
        val used = ArrayList<Int>()
        var filled = 0L
        for ((i, p) in photos.withIndex()) {
            val a = overlap(p, region)
            if (a == 0L || used.any { CoverHold.samePhoto(photos[it], p) }) continue
            used += i
            filled += a - used.dropLast(1).sumOf { overlap(photos[it], intersect(p, region)) }
        }
        return if (filled >= EXPLAINED * area(region)) used else emptyList()
    }

    /** Cut by the top or the bottom of [view]: a slice, more of it may still come. */
    fun cutAbove(r: IntArray, view: IntArray) = r[1] <= view[1] + EDGE_PX || r[3] >= view[3] - EDGE_PX

    /** Touches one side of [view] only. In a carousel that is a cut photo; one that touches both is as wide as the screen. */
    fun atOneSide(r: IntArray, view: IntArray) = (r[0] <= view[0] + EDGE_PX) != (r[2] >= view[2] - EDGE_PX)

    /** The edge of the next photo in a carousel. The model scored such strips .9 where the photo itself got ~0. */
    fun isSideStrip(r: IntArray, view: IntArray): Boolean {
        val w = r[2] - r[0]
        return atOneSide(r, view) && w < STRIP_WIDTH * (view[2] - view[0]) && r[3] - r[1] >= STRIP_ASPECT * w
    }

    /** Whole on screen: neither a side strip nor cut by the top or bottom of [view]. */
    fun isWhole(r: IntArray, view: IntArray) = !isSideStrip(r, view) && !cutAbove(r, view)

    /** Region edges move this much with the cell grid and growing, without showing more of the photo. */
    const val TOL = 48

    /**
     * May a larger box [now] reuse the scores of a smaller box [then] inside it (classified at [baseArea])? Only while the photo is
     * still cut by [view] on the side where it grows: that avoids classifying it at every scroll step. Once it stands free there, the
     * whole photo is judged. Where [then] lay does not matter: a photo that is opening or swiped in is cut without touching the top or
     * the bottom, and its answer used to stay for good (five of the seven needless covers of 27 Dec 2026, `ml/frame_gap.py`).
     */
    fun mayReuseGrown(then: IntArray, now: IntArray, view: IntArray, baseArea: Long, growMax: Double): Boolean =
        area(now) <= baseArea * growMax && (cutAbove(now, view) || (atOneSide(now, view) && !outgrewUpDown(then, now)))

    private fun outgrewUpDown(then: IntArray, now: IntArray) = now[1] < then[1] - TOL || now[3] > then[3] + TOL
    private fun outgrewSideways(then: IntArray, now: IntArray) = now[0] < then[0] - TOL || now[2] > then[2] + TOL

    /**
     * Was [then] a cut view of the photo that [now] shows free of the same edge? Then its answer is not taken over, even when the
     * boxes differ by less than [TOL]. A region that shows less than [then] (a finder's smaller cut, a badge) keeps the answer.
     */
    fun cutThenFree(then: IntArray, thenCutAbove: Boolean, thenAtOneSide: Boolean, now: IntArray, view: IntArray): Boolean =
        now[0] <= then[0] + EDGE_PX && now[1] <= then[1] + EDGE_PX && now[2] >= then[2] - EDGE_PX && now[3] >= then[3] - EDGE_PX &&
            ((thenCutAbove && !cutAbove(now, view)) || (thenAtOneSide && !atOneSide(now, view)))

    /**
     * One remembered [photo] fills most of [region], but the region shows more of it: above or below, or at the side where the photo
     * was cut ([wasAtOneSide]). Then it is judged again. A neighbour glued on at the side is no reason ([explained]).
     */
    fun showsMore(photo: IntArray, wasAtOneSide: Boolean, region: IntArray, view: IntArray): Boolean =
        (outgrewUpDown(photo, region) && !cutAbove(region, view)) ||
            (wasAtOneSide && !atOneSide(region, view) && outgrewSideways(photo, region))

    private fun intersect(a: IntArray, b: IntArray) = intArrayOf(max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    private fun area(r: IntArray) = max(0, r[2] - r[0]).toLong() * max(0, r[3] - r[1])
    private fun overlap(a: IntArray, b: IntArray) = area(intersect(a, b))
}
