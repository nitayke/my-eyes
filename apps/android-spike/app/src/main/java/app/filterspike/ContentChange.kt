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
 * Pure (no android.graphics) so it runs in JVM unit tests. Rects are IntArray(left, top, right, bottom) in the
 * bitmap's coordinates; [area] is the sampled rect (the content area in bitmap coordinates).
 */
object ContentChange {

    /** Changed samples, or -1 when the grids cannot be compared. */
    fun changedCount(prev: IntArray, cur: IntArray): Int =
        if (prev.size != cur.size) -1 else prev.indices.count { prev[it] != cur[it] }

    /**
     * True when at least one sample changed and every changed sample lies inside one of [regions], each grown by
     * [marginPx] on every side (a progress bar or a caption overlay at the player's edge still counts as inside).
     */
    fun confinedToRegions(
        prev: IntArray, cur: IntArray, sigW: Int, sigH: Int, area: IntArray, regions: List<IntArray>, marginPx: Int,
    ): Boolean {
        if (prev.size != sigW * sigH || cur.size != sigW * sigH || regions.isEmpty()) return false
        val w = area[2] - area[0]
        val h = area[3] - area[1]
        if (w <= 0 || h <= 0) return false
        var changed = 0
        for (j in 0 until sigH) for (i in 0 until sigW) {
            val k = j * sigW + i
            if (prev[k] == cur[k]) continue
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
