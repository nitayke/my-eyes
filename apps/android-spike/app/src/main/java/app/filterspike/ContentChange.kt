package app.filterspike

/**
 * Where did a screen change between two coarse samples (the `frameSig` grid of `FilterService`)?
 *
 * A playing video (YouTube watch page, a Facebook clip) fires content events about every frame, and each one used to
 * run a full scan: capture, cell map, photo regions, classifier, about once a second (battery A/B, 18 Dec 2026:
 * ~3x the drain of the same video without the service, YouTube janky frames 0.1% -> 21%). When every changed sample
 * lies inside a region the last scan already found, the layout did not move: only the photo/video itself changed.
 * The scan then reuses the last regions and the next content scan waits longer (`CONTENT_VIDEO_GAP_MS`).
 *
 * A sample counts as changed only past [TOLERANCE] on some colour channel: YouTube's ambient mode tints the whole
 * watch page with the video's colours (phone, 18 Dec 2026: outside the player at most 14 per channel between frames,
 * inside it a median of 72), and a new photo changes far more than that.
 *
 * Pure (no android.graphics) so it runs in JVM unit tests. Rects are IntArray(left, top, right, bottom) in the
 * bitmap's coordinates; [area] is the sampled rect (the content area in bitmap coordinates).
 */
object ContentChange {
    const val TOLERANCE = 24

    /** Largest difference of one colour channel between two ARGB pixels. */
    fun channelDiff(a: Int, b: Int): Int {
        val dr = kotlin.math.abs((a shr 16 and 0xff) - (b shr 16 and 0xff))
        val dg = kotlin.math.abs((a shr 8 and 0xff) - (b shr 8 and 0xff))
        val db = kotlin.math.abs((a and 0xff) - (b and 0xff))
        return maxOf(dr, dg, db)
    }

    private fun changed(a: Int, b: Int, tol: Int) = a != b && channelDiff(a, b) > tol

    /** The samples that lie in one of [masks]: our own covers, in a display capture. Null = none. */
    fun masked(sigW: Int, sigH: Int, area: IntArray, masks: List<IntArray>): BooleanArray? {
        if (masks.isEmpty()) return null
        val w = area[2] - area[0]
        val h = area[3] - area[1]
        return BooleanArray(sigW * sigH) { k ->
            val x = area[0] + (2 * (k % sigW) + 1) * w / (2 * sigW)
            val y = area[1] + (2 * (k / sigW) + 1) * h / (2 * sigH)
            masks.any { OwnCovers.inside(it, x, y) }
        }
    }

    /** [cur] with the masked samples taken from [prev]: whatever is under our covers counts as unchanged. */
    fun ignoring(prev: IntArray, cur: IntArray, masked: BooleanArray?): IntArray =
        if (masked == null || prev.size != cur.size || masked.size != cur.size) cur
        else IntArray(cur.size) { if (masked[it]) prev[it] else cur[it] }

    /** Changed samples, or -1 when the grids cannot be compared. */
    fun changedCount(prev: IntArray, cur: IntArray, tol: Int = TOLERANCE): Int =
        if (prev.size != cur.size) -1 else prev.indices.count { changed(prev[it], cur[it], tol) }

    /**
     * Share of samples that changed, 0..1: of the whole grid or of the samples inside [regions], whichever is larger (a
     * video is a small part of a watch page). Masked samples (our own covers in a display capture) are excluded from both
     * numerator and denominator so >60% screen coverage never hides a page replacement. 1 when the grids cannot be compared.
     */
    fun changedShare(
        prev: IntArray, cur: IntArray, sigW: Int, sigH: Int, area: IntArray, regions: List<IntArray>, tol: Int = TOLERANCE,
        masked: BooleanArray? = null,
    ): Float {
        if (prev.size != sigW * sigH || cur.size != sigW * sigH) return 1f
        val useMask = masked != null && masked.size == cur.size
        val w = area[2] - area[0]
        val h = area[3] - area[1]
        var unmasked = 0; var all = 0; var inside = 0; var insideChanged = 0
        for (j in 0 until sigH) for (i in 0 until sigW) {
            val k = j * sigW + i
            if (useMask && masked!![k]) continue
            unmasked++
            val x = area[0] + (2 * i + 1) * w / (2 * sigW)
            val y = area[1] + (2 * j + 1) * h / (2 * sigH)
            val inRegion = regions.any { r -> x >= r[0] && x < r[2] && y >= r[1] && y < r[3] }
            if (inRegion) inside++
            if (!changed(prev[k], cur[k], tol)) continue
            all++
            if (inRegion) insideChanged++
        }
        val wholeShare = if (unmasked == 0) 0f else all.toFloat() / maxOf(unmasked, cur.size / 10)
        return maxOf(wholeShare, if (inside == 0) 0f else insideChanged.toFloat() / inside)
    }

    /**
     * True when at least one sample changed and every changed sample lies inside one of [regions], each grown by
     * [marginPx] on every side (a progress bar or a caption overlay at the player's edge still counts as inside).
     */
    fun confinedToRegions(
        prev: IntArray, cur: IntArray, sigW: Int, sigH: Int, area: IntArray, regions: List<IntArray>, marginPx: Int,
        tol: Int = TOLERANCE,
    ): Boolean {
        if (prev.size != sigW * sigH || cur.size != sigW * sigH || regions.isEmpty()) return false
        val w = area[2] - area[0]
        val h = area[3] - area[1]
        if (w <= 0 || h <= 0) return false
        var changed = 0
        for (j in 0 until sigH) for (i in 0 until sigW) {
            val k = j * sigW + i
            if (!changed(prev[k], cur[k], tol)) continue
            changed++
            // The same sample position frameSig reads.
            val x = area[0] + (2 * i + 1) * w / (2 * sigW)
            val y = area[1] + (2 * j + 1) * h / (2 * sigH)
            val inside = regions.any { r ->
                x >= r[0] - marginPx && x < r[2] + marginPx && y >= r[1] - marginPx && y < r[3] + marginPx
            }
            if (!inside) return false
        }
        return changed > 0
    }
}
