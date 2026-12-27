package app.filterspike

/**
 * When to scan again although nothing new happened on the screen: photos the last scan had no time for, and content events that
 * came too soon after the scan before them.
 *
 * Pure (no android.*) so it runs in JVM unit tests.
 */
object ScanPlan {
    /** Scans in a row for leftover photos, counted from the last motion: a full screen of small thumbnails needs 2-5, and a screen that never stands still has to end too. */
    const val MAX_REST_SCANS = 6
    /** A capture that failed is tried again this many times; after that only a new event brings the next one. */
    const val MAX_CAPTURE_RETRIES = 2

    /**
     * Go on at once with the photos that got no score ([FilterService.MAX_CLASSIFY], [FilterService.CLASSIFY_BUDGET_MS])? The scored
     * ones come from the cache, so each scan gets further. One that scored nothing would only repeat itself.
     */
    fun scanRest(left: Int, scored: Int, restScans: Int): Boolean = left > 0 && scored > 0 && restScans < MAX_REST_SCANS

    /** Milliseconds until a content event may start a scan (0 = now): a quiet moment after the last motion, and [gapMs] after the last content scan. */
    fun contentWait(now: Long, lastMotionAt: Long, lastContentScanAt: Long, gapMs: Long): Long =
        maxOf(0L, lastMotionAt + FilterService.CONTENT_QUIET_MS - now, lastContentScanAt + gapMs - now)

    /** The gap after a content scan that found the same screen: an app that sends events all the time does not need a screenshot every 0.8 s. */
    fun longerGap(gapMs: Long): Long = minOf(gapMs * 3 / 2, FilterService.CONTENT_VIDEO_GAP_MS)
}
