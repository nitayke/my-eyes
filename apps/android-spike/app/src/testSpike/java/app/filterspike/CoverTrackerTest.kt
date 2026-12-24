package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** The life of a cover as the developer's cover log records it ([CoverTracker]). */
class CoverTrackerTest {
    private var n = 0
    private val t = CoverTracker { "id${n++}" }
    private val view = intArrayOf(0, 104, 1080, 2392)
    private val photo = intArrayOf(0, 328, 1080, 1768)
    private val none = emptyList<IntArray>()

    private fun scan(now: Long, shown: List<IntArray> = none, waiting: List<IntArray> = none, pkg: String = "wa", cls: String = "Status", v: IntArray = view) =
        t.applied(pkg, cls, now, shown, waiting, v)

    /** The bug of 24 Dec 2026: covered by the first scan, uncovered by the next one of the same screen. */
    @Test fun coverDroppedByTheNextScanIsAFlash() {
        val e = scan(1000, shown = listOf(photo)).single()
        assertEquals("no", e.flash)
        assertEquals(e, scan(1400).single())
        assertEquals(CoverTracker.End.SCAN, e.end)
        assertEquals("yes", e.flash)
        assertEquals(400, e.shownMs)
        assertTrue(t.open.isEmpty())
    }

    @Test fun longCoverIsNotAFlash() {
        val e = scan(1000, shown = listOf(photo)).single()
        assertTrue(scan(3000, shown = listOf(photo)).isEmpty())
        scan(5000)
        assertEquals("no", e.flash)
        assertEquals(4000, e.shownMs)
    }

    @Test fun deniedSecondLookWasNeverShown() {
        val e = scan(1000, waiting = listOf(photo)).single()
        scan(1400)
        assertEquals(CoverTracker.End.DENIED, e.end)
        assertEquals("no", e.flash)
        assertEquals(0, e.shownMs)
    }

    @Test fun confirmedSecondLookIsTheSameRecord() {
        val e = scan(1000, waiting = listOf(photo)).single()
        assertEquals(e, scan(1400, shown = listOf(photo)).single())
        assertTrue(e.waited)
        assertEquals(1400, e.shownAt)
        val f = CoverTracker { "x" }.also { it.applied("wa", "Status", 1000, none, listOf(photo), view) }
        assertEquals(1200, f.released(1200).single().shownAt)
    }

    @Test fun motionThenCleanIsMaybeAFlash() {
        val e = scan(1000, shown = listOf(photo)).single()
        t.cleared(1200)
        scan(1600)
        assertEquals(CoverTracker.End.MOTION, e.end)
        assertEquals("maybe", e.flash)
        assertEquals(200, e.shownMs)
    }

    @Test fun motionThenTheSameCoverIsABlink() {
        val e = scan(1000, shown = listOf(photo)).single()
        t.cleared(1200)
        scan(1550, shown = listOf(photo))
        assertEquals(1, e.blinks)
        assertEquals(350, e.gapMs)
        assertEquals(1, t.open.size)
    }

    @Test fun anotherScreenStartsANewRecord() {
        val e = scan(1000, shown = listOf(photo), cls = "Home").single()
        t.cleared(1200)
        val touched = scan(1500, shown = listOf(photo), cls = "Status")
        assertEquals(CoverTracker.End.LEFT, e.end)
        assertEquals("no", e.flash)
        assertEquals(2, touched.size)
        assertEquals("Status", t.open.single().cls)
    }

    @Test fun openingAnotherScreenThatIsCleanIsMaybeAFlash() {
        val e = scan(1000, shown = listOf(photo), cls = "Home").single()
        t.cleared(1100)
        scan(1500, cls = "Status")
        assertEquals(CoverTracker.End.WINDOW, e.end)
        assertEquals("maybe", e.flash)
    }

    @Test fun scrolledAwayOrLeftIsNoFlash() {
        val a = scan(1000, shown = listOf(photo)).single()
        scan(1500, v = intArrayOf(0, 1700, 1080, 4000))
        assertEquals(CoverTracker.End.SCROLLED, a.end)
        assertEquals("no", a.flash)
        val b = scan(2000, shown = listOf(photo)).single()
        t.cleared(2100)
        scan(9000)
        assertEquals(CoverTracker.End.LEFT, b.end)
        assertEquals("no", b.flash)
        val c = scan(9500, shown = listOf(photo)).single()
        scan(9900, pkg = "yt")
        assertEquals(CoverTracker.End.LEFT, c.end)
    }
}
