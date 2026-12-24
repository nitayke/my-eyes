package app.filterspike

/**
 * Two looks before a borderline cover (24 Dec 2026). A photo that is just opening is captured dimmed, shrunk, cut or as a
 * low-resolution placeholder, and the model scores such a frame worse than the settled photo: a cover flashed over a modest
 * photo and went away with the next scan. So a new cover whose scores pass the thresholds by little
 * ([ModestyThresholds.isClear] false) waits for one more capture, about [FilterService.CAPTURE_GAP_MS] after the first. A clear
 * hit shows at once, a cover already on screen is never taken down to wait, and the second look always decides.
 *
 * Pure (no android.graphics) so it runs in JVM unit tests. Rects are IntArray(left, top, right, bottom).
 */
object CoverHold {
    /**
     * May this scan hold covers back? Not while scrolling (covers must arrive before the photo is read, and the next scan
     * is not a second look at the same pixels), not under a veil (it would come down over a photo known to be suspect), and
     * not when it is itself the second look ([confirming]): a playing video must not postpone its cover for ever.
     */
    fun mayHold(reason: String, confirming: Boolean, veilUp: Boolean): Boolean =
        !confirming && !veilUp && reason != "scroll" && reason != "scrolling"

    /** The same photo, give or take the finder's cut: the overlap is at least half of the smaller rect. */
    fun samePhoto(a: IntArray, b: IntArray): Boolean {
        val w = minOf(a[2], b[2]) - maxOf(a[0], b[0])
        val h = minOf(a[3], b[3]) - maxOf(a[1], b[1])
        if (w <= 0 || h <= 0) return false
        fun area(r: IntArray) = (r[2] - r[0]).toLong() * (r[3] - r[1])
        return 2L * w * h >= minOf(area(a), area(b))
    }

    /** Hold this cover? [clear]: its scores pass by a margin; [covered]: covers on screen now, in the same coordinates. */
    fun hold(rect: IntArray, clear: Boolean, covered: List<IntArray>): Boolean = !clear && covered.none { samePhoto(it, rect) }
}
