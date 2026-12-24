package app.filterspike

/**
 * Tracked scrolling where the screenshot shows our own covers (24 Dec 2026): Android 11-13 has only the display capture. Until now
 * the covers were dropped at the first scroll event there and came back when the screen stood still, so everything was
 * uncovered while it scrolled. Now they ride along as on Android 14+, and a scan does not judge what it cannot see: a photo
 * under one of our covers keeps it ([plan] leaves it out), the rest of the screen is classified as usual.
 *
 * What a hidden photo turned into is not known, so when something hints that a cover no longer fits (a carousel moved, the
 * screen changed around it, part of the photo sticks out) the service takes the covers off for one capture and looks again.
 *
 * Pure (no android.graphics) so it runs in JVM unit tests. Rects are IntArray(left, top, right, bottom), one coordinate space.
 */
object OwnCovers {
    /** A cover on screen. [openTop] / [openBottom]: its photo was cut by the screen's edge there, so more of it may come in. */
    class Own(val rect: IntArray, val openTop: Boolean, val openBottom: Boolean)

    /** [classify]: regions to look at. [grown]: by cover index, the cover stretched over what has come in. [drift]: a cover sits off its photo. */
    class Plan(val classify: List<IntArray>, val grown: Map<Int, IntArray>, val drift: Boolean)

    /** Region edges move this much from scan to scan. */
    const val SIDE_TOL = 48
    /** The rest of a covered photo starts right at its cover. */
    const val TOUCH_TOL = 24
    /** A strip thinner than this is the finder's noise. */
    const val GROW_MIN = 16
    /** So little: a neighbour, classified and covered whole. */
    const val TOUCHED = 0.25f
    /** A strip up to this share of the cover's height, on a side where the photo was whole: the cover slipped. */
    const val DRIFT = 0.25f

    /** Share of [r] under [masks], sampled (masks overlap each other). */
    fun share(r: IntArray, masks: List<IntArray>): Float {
        if (masks.isEmpty() || r[2] <= r[0] || r[3] <= r[1]) return 0f
        var n = 0
        for (j in 0 until GRID) for (i in 0 until GRID) {
            val x = r[0] + (2 * i + 1) * (r[2] - r[0]) / (2 * GRID)
            val y = r[1] + (2 * j + 1) * (r[3] - r[1]) / (2 * GRID)
            if (masks.any { inside(it, x, y) }) n++
        }
        return n.toFloat() / (GRID * GRID)
    }

    fun inside(r: IntArray, x: Int, y: Int) = x >= r[0] && x < r[2] && y >= r[1] && y < r[3]

    /**
     * [regions]: photos the finder saw in the capture; [covers]: ours, where they were drawn in it; [masks]: the pixels that may
     * be ours (the covers with a margin for the motion during the capture); [minSide]: smaller pieces are not photos.
     */
    fun plan(regions: List<IntArray>, covers: List<Own>, masks: List<IntArray>, minSide: Int): Plan {
        val classify = ArrayList<IntArray>()
        val grown = HashMap<Int, IntArray>()
        var drift = false
        for (r in regions) {
            val i = covers.indices.firstOrNull { sameColumn(r, covers[it].rect) && reaches(r, covers[it].rect) }
            if (i != null) {
                val c = covers[i]
                val up = c.rect[1] - r[1]; val down = r[3] - c.rect[3]
                val growUp = up >= GROW_MIN && c.openTop
                val growDown = down >= GROW_MIN && c.openBottom
                if (growUp || growDown) {
                    val g = grown[i] ?: c.rect.copyOf()
                    if (growUp) g[1] = minOf(g[1], r[1])
                    if (growDown) g[3] = maxOf(g[3], r[3])
                    grown[i] = g
                    // The other side may still hold another photo, joined to this one by the finder.
                    if ((growUp || up < minSide) && (growDown || down < minSide)) continue
                }
                val thin = (c.rect[3] - c.rect[1]) * DRIFT
                if ((up >= GROW_MIN && !c.openTop && up <= thin) || (down >= GROW_MIN && !c.openBottom && down <= thin)) drift = true
            }
            val s = share(r, masks)
            when {
                s <= TOUCHED -> classify += r
                else -> largestFree(r, masks, minSide)?.let { classify += it }   // none: it is the covered photo itself
            }
        }
        return Plan(classify, grown, drift)
    }

    private fun sameColumn(r: IntArray, c: IntArray) = kotlin.math.abs(r[0] - c[0]) <= SIDE_TOL && kotlin.math.abs(r[2] - c[2]) <= SIDE_TOL

    /** [r] overlaps [c] or touches it. A wider gap is the space between two photos of a feed: the cover must not grow over the next one. */
    private fun reaches(r: IntArray, c: IntArray) = r[1] <= c[3] + TOUCH_TOL && r[3] >= c[1] - TOUCH_TOL

    /** The largest strip of [r] beside the masks; null when none is a photo's size. */
    private fun largestFree(r: IntArray, masks: List<IntArray>, minSide: Int): IntArray? {
        var best = r
        // Each mask cuts the rest once: take the largest of the four strips around it.
        for (m in masks) {
            if (m[0] >= best[2] || m[2] <= best[0] || m[1] >= best[3] || m[3] <= best[1]) continue
            best = listOf(
                intArrayOf(best[0], best[1], best[2], m[1]), intArrayOf(best[0], m[3], best[2], best[3]),
                intArrayOf(best[0], best[1], m[0], best[3]), intArrayOf(m[2], best[1], best[2], best[3]),
            ).maxByOrNull { maxOf(0, it[2] - it[0]).toLong() * maxOf(0, it[3] - it[1]) }!!
            if (best[2] - best[0] < minSide || best[3] - best[1] < minSide) return null
        }
        return best
    }

    private const val GRID = 12
}
