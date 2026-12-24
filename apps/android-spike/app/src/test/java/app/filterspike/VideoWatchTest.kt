package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The service's own looks at a playing video ([VideoWatch]). */
class VideoWatchTest {
    private val video = intArrayOf(270, 104, 2191, 1036)

    @Test fun movingVideoIsWatchedWithoutEnd() {
        val w = VideoWatch()
        repeat(500) { assertEquals(VideoWatch.MOVING_MS, w.next(changed = true, covered = false, playing = false)) }
    }

    @Test fun stillScreenIsLeftAlone() {
        val w = VideoWatch()
        assertEquals(1000L, w.next(changed = false, covered = false, playing = false))
        assertEquals(2000L, w.next(changed = false, covered = false, playing = false))
        assertNull(w.next(changed = false, covered = false, playing = false))
        assertNull(w.next(changed = false, covered = true, playing = false))
        w.restart()
        assertEquals(1000L, w.next(changed = false, covered = false, playing = false))
    }

    @Test fun soundKeepsSlowLooksGoing() {
        val w = VideoWatch()
        repeat(2) { w.next(changed = false, covered = false, playing = true) }
        repeat(50) { assertEquals(VideoWatch.SLOW_MS, w.next(changed = false, covered = false, playing = true)) }
        assertEquals(VideoWatch.MOVING_MS, w.next(changed = true, covered = false, playing = true))
    }

    /** A wrong cover comes down fast; one that every look confirms does not cost two scans a second for ever. */
    @Test fun coveredVideoIsCheckedFasterAtFirst() {
        val w = VideoWatch()
        repeat(VideoWatch.FAST_LOOKS) { assertEquals(VideoWatch.COVERED_MS, w.next(changed = true, covered = true, playing = false)) }
        assertEquals(VideoWatch.MOVING_MS, w.next(changed = true, covered = true, playing = false))
        w.next(changed = true, covered = false, playing = false)
        assertEquals(VideoWatch.COVERED_MS, w.next(changed = true, covered = true, playing = false))
    }

    @Test fun modelRunsOnANewSceneAndNowAndThenOnTheSame() {
        assertTrue(VideoWatch.worthModel(0.8f, sinceModelMs = 900, covered = false))
        assertFalse(VideoWatch.worthModel(0.1f, sinceModelMs = 900, covered = false))
        assertTrue(VideoWatch.worthModel(0.1f, sinceModelMs = 2000, covered = false))
        assertTrue(VideoWatch.worthModel(0.01f, sinceModelMs = 400, covered = true))
    }

    @Test fun oneCleanFrameDoesNotUncoverAVideo() {
        val wider = intArrayOf(204, 104, 2460, 1036)
        assertEquals(listOf(0), VideoWatch.doubtful(listOf(video), found = emptyList(), regions = listOf(wider)))
        // Found again, or its photo is gone: nothing to doubt.
        assertEquals(emptyList<Int>(), VideoWatch.doubtful(listOf(video), found = listOf(wider), regions = listOf(wider)))
        assertEquals(emptyList<Int>(), VideoWatch.doubtful(listOf(video), found = emptyList(), regions = emptyList()))
    }

    @Test fun changedShareLooksAtTheVideoItself() {
        val prev = IntArray(100)
        val area = intArrayOf(0, 0, 100, 100)
        val top = listOf(intArrayOf(0, 0, 100, 20))   // two rows of ten
        val cut = prev.copyOf().also { for (k in 0 until 20) it[k] = 0xffffff }
        assertEquals(1f, ContentChange.changedShare(prev, cut, 10, 10, area, top), 1e-6f)
        assertEquals(0.2f, ContentChange.changedShare(prev, cut, 10, 10, area, emptyList()), 1e-6f)
        assertEquals(0f, ContentChange.changedShare(prev, prev, 10, 10, area, top), 1e-6f)
        val slight = IntArray(100) { 0x0a0a0a }   // a tint is not a change
        assertEquals(0f, ContentChange.changedShare(prev, slight, 10, 10, area, top), 1e-6f)
    }
}
