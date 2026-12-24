package app.filterspike

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Which covers wait for a second look ([CoverHold]). */
class CoverHoldTest {
    private val photo = intArrayOf(0, 328, 1080, 1768)

    @Test fun borderlineNewCoverWaits() = assertTrue(CoverHold.hold(photo, clear = false, covered = emptyList()))

    @Test fun clearCoverShowsAtOnce() = assertFalse(CoverHold.hold(photo, clear = true, covered = emptyList()))

    /** Otherwise a borderline photo would blink at every rescan. */
    @Test fun coverOnScreenIsNotTakenDown() {
        assertFalse(CoverHold.hold(photo, clear = false, covered = listOf(intArrayOf(0, 389, 1080, 1739))))
        assertFalse(CoverHold.hold(intArrayOf(0, 700, 1080, 1000), clear = false, covered = listOf(photo)))
        assertTrue(CoverHold.hold(photo, clear = false, covered = listOf(intArrayOf(0, 1700, 1080, 2300))))
    }

    @Test fun secondLookAlwaysDecides() {
        assertTrue(CoverHold.mayHold("window", confirming = false, veilUp = false))
        assertFalse(CoverHold.mayHold("window", confirming = true, veilUp = false))
    }

    @Test fun neverWhileScrollingOrUnderAVeil() {
        assertFalse(CoverHold.mayHold("scroll", confirming = false, veilUp = false))
        assertFalse(CoverHold.mayHold("scrolling", confirming = false, veilUp = false))
        assertFalse(CoverHold.mayHold("window", confirming = false, veilUp = true))
    }
}
