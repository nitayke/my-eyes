package app.filterspike

/**
 * When to look again at a screen that sends no events (24 Dec 2026). A full-screen video plays without accessibility events:
 * a wrong cover stayed until the next touch (cover log: 1.7-1.8 s on a cockfight film), and an immodest scene could show
 * uncovered just as long. So after every scan the service looks again by itself: a capture and a comparison with the last
 * scanned screen (`frameSig`, ~1 ms). The model runs only when the picture changed enough ([worthModel]).
 *
 * A still screen is looked at [STILL_LOOKS] more times, slower each time, and then left alone until something happens; while
 * sound plays (a film on a still scene, a slide show) the slow looks go on.
 *
 * Pure (no android.*) so it runs in JVM unit tests. Main thread only.
 */
class VideoWatch {
    private var still = 0
    private var coveredLooks = 0

    /** A touch, a scroll or a new window was scanned: start over. */
    fun restart() { still = 0; coveredLooks = 0 }

    /**
     * Milliseconds until the next look, null = stop. [changed]: the look just done found another picture than the scan before;
     * [covered]: covers are on screen; [playing]: some app plays sound.
     */
    fun next(changed: Boolean, covered: Boolean, playing: Boolean): Long? {
        coveredLooks = if (covered) coveredLooks + 1 else 0
        if (changed) {
            still = 0
            // A cover that several looks confirmed is probably right: no need to hurry any more.
            return if (covered && coveredLooks <= FAST_LOOKS) COVERED_MS else MOVING_MS
        }
        still++
        return when {
            still <= STILL_LOOKS -> MOVING_MS * still
            playing -> SLOW_MS
            else -> null
        }
    }

    companion object {
        const val COVERED_MS = 500L
        const val MOVING_MS = 1000L
        const val SLOW_MS = 4000L
        const val STILL_LOOKS = 2
        const val FAST_LOOKS = 6
        /** At least this share of the photo's samples changed: another scene, classify now. */
        const val NEW_SCENE = 0.5f
        /** The same scene moving: classify at most this often (measured 18 Dec 2026: about +2 %/h of battery). */
        const val SAME_SCENE_MS = 2000L

        /** Does a changed picture need the model? Always under a cover, since a wrong one must come down fast. */
        fun worthModel(share: Float, sinceModelMs: Long, covered: Boolean): Boolean =
            covered || share >= NEW_SCENE || sinceModelMs >= SAME_SCENE_MS

        /**
         * Covers on screen that this look found clean although their photo is still there (indices into [covers]). One clean
         * frame of a film is not enough to uncover it: the cover stays until the next look, ~340 ms later, agrees.
         */
        fun doubtful(covers: List<IntArray>, found: List<IntArray>, regions: List<IntArray>): List<Int> = covers.indices.filter { i ->
            found.none { CoverHold.samePhoto(it, covers[i]) } && regions.any { CoverHold.samePhoto(it, covers[i]) }
        }
    }
}
