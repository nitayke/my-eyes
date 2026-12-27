package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ScanPlanTest {

    /** Scans of one screen that scores [perScan] photos at a time, until nothing plans another. Returns (scans, photos left). */
    private fun scan(photos: Int, perScan: Int, keepsChanging: Boolean = false): Pair<Int, Int> {
        var left = photos
        var restScans = 0
        var scans = 0
        while (true) {
            val scored = minOf(perScan, left)
            left -= scored
            scans++
            val again = ScanPlan.scanRest(left, scored, restScans)
            if (!again) return scans to left
            restScans++
            if (keepsChanging) left = photos   // none of the scores fits the next frame
        }
    }

    @Test
    fun everyPhotoOfAStillScreenGetsItsTurn() {
        assertEquals("a grid that fits one scan", 1 to 0, scan(photos = 9, perScan = 12))
        assertEquals("16 photos in 3 columns", 2 to 0, scan(photos = 16, perScan = 12))
        assertEquals("32 thumbnails in 4 columns, a slow phone", 6 to 0, scan(photos = 32, perScan = 6))
    }

    @Test
    fun aScreenThatNeverStandsStill_stops() {
        assertEquals(1 + ScanPlan.MAX_REST_SCANS, scan(photos = 20, perScan = 12, keepsChanging = true).first)
    }

    @Test
    fun aScanThatScoredNothing_isNotRepeated() {
        assertFalse(ScanPlan.scanRest(left = 5, scored = 0, restScans = 0))
        assertFalse(ScanPlan.scanRest(left = 0, scored = 12, restScans = 0))
        assertTrue(ScanPlan.scanRest(left = 1, scored = 12, restScans = 0))
    }

    @Test
    fun contentEvent_waitsForTheLaterOfTheTwoLimits() {
        val gap = FilterService.CONTENT_MIN_GAP_MS
        assertEquals("long after both", 0L, ScanPlan.contentWait(10_000, lastMotionAt = 5_000, lastContentScanAt = 5_000, gapMs = gap))
        assertEquals("300 ms after a touch", 100L, ScanPlan.contentWait(10_000, lastMotionAt = 9_700, lastContentScanAt = 5_000, gapMs = gap))
        assertEquals("300 ms after a content scan", 500L, ScanPlan.contentWait(10_000, lastMotionAt = 5_000, lastContentScanAt = 9_700, gapMs = gap))
        assertEquals("beside a video", 1_700L, ScanPlan.contentWait(10_000, lastMotionAt = 9_700, lastContentScanAt = 9_700, gapMs = FilterService.CONTENT_VIDEO_GAP_MS))
        assertEquals("before anything happened", 0L, ScanPlan.contentWait(10_000, lastMotionAt = 0, lastContentScanAt = 0, gapMs = gap))
    }

    @Test
    fun sameScreenAgainAndAgain_growsTheGapUpToTheVideoGap() {
        val gaps = generateSequence(FilterService.CONTENT_MIN_GAP_MS) { ScanPlan.longerGap(it) }.take(6).toList()
        assertEquals(listOf(800L, 1200L, 1800L, 2000L, 2000L, 2000L), gaps)
    }
}
