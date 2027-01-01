package app.filterspike

import app.filterspike.ScrollReplay.After
import app.filterspike.ScrollReplay.Before
import app.filterspike.ScrollReplay.Motion
import app.filterspike.ScrollReplay.Score
import app.filterspike.ScrollReplay.first
import app.filterspike.ScrollReplay.play
import app.filterspike.ScrollReplay.tape
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The covers of 26 Dec 2026 and today's over the same scrolls ([ScrollReplay]): recorded gestures of the phone and made-up drags and flicks, at 60 and 90 frames a second.
 * The rule for every change here: no kind of gesture may show more of a photo than before. The table is in the test's output.
 */
class ScrollReplayTest {

    private fun both(motions: List<Motion>, bars: Boolean = false): Pair<Score, Score> {
        val before = Score(); val after = Score()
        for ((i, m) in motions.withIndex()) for (hz in intArrayOf(60, 90)) {
            val t = tape(m, hz, 100L + i, bars); val f = first(t)
            before.add(play(t, Before(f), f)); after.add(play(t, After(f, ScreenBars.Seen(t.top, t.bottom, !bars, !bars)), f))
        }
        return before to after
    }

    @Test
    fun coversStayCloserToTheirPhotosAndNeverShowMoreOfThem() {
        val groups = ScrollReplay.recordedGestures().groupBy { "phone, ${it.name}" } + ScrollReplay.handMade(12).groupBy { it.name }
        assertTrue("the recorded gestures are missing", groups.size == 11)
        val wrong = ArrayList<String>()
        for ((kind, motions) in groups) {
            val (b, a) = both(motions)
            println("== $kind (${motions.size})\n  before ${b.line()}\n  after  ${a.line()}")
            if (a.shows > b.shows) wrong += "$kind: shows more of the photos, ${b.shows} -> ${a.shows}"
            if (a.wholeShows > b.wholeShows) wrong += "$kind: shows more of photos that were covered whole, ${b.wholeShows} -> ${a.wholeShows}"
            if (a.mean > b.mean) wrong += "$kind: farther from the photos, ${b.mean} -> ${a.mean}"
            if (a.slips > b.slips) wrong += "$kind: slips more often, ${b.slips} -> ${a.slips}"
        }
        assertTrue(wrong.joinToString("\n"), wrong.isEmpty())
    }

    @Test
    fun anOrdinaryScrollThroughAFeedIsClearlyBetter() {
        val (b, a) = both(ScrollReplay.recordedGestures().filter { it.name == "feed" })
        assertTrue("distance ${b.mean} -> ${a.mean}", a.mean < b.mean * 0.55)
        assertTrue("slips ${b.slips} -> ${a.slips}", a.slips < b.slips * 0.25)
        assertTrue("shows ${b.shows} -> ${a.shows}", a.shows < b.shows * 0.25)
    }

    /** Bars of the app cut the photos, and nobody told where: the covers learn it from the first scans. */
    @Test
    fun photosThatComeInFromBehindAnAppsBarAreCoveredAsTheyCome() {
        val (b, a) = both(ScrollReplay.recordedGestures().filter { it.name == "feed" }, bars = true)
        println("== feed with bars\n  before ${b.line()}\n  after  ${a.line()}")
        assertTrue("shows ${b.shows} -> ${a.shows}", a.shows < b.shows * 0.7)
        assertTrue("shows of whole photos ${b.wholeShows} -> ${a.wholeShows}", a.wholeShows <= b.wholeShows)
    }

    /** A carousel or a shelf: the covers went nowhere until the next scan, and now go along. In a pager with one photo to a page nothing may get worse. */
    @Test
    fun coversGoSidewaysWithTheirRow() {
        for (whole in booleanArrayOf(false, true)) for ((kind, motions) in (if (whole) ScrollReplay.pages(40) else ScrollReplay.handMade(12)).withIndex().groupBy { it.value.name }) {
            val before = Score(); val after = Score()
            for ((i, m) in motions) for (hz in intArrayOf(60, 90)) {
                val t = ScrollReplay.sideTape(m, hz, 300L + i, whole); val f = first(t)
                before.add(play(t, ScrollReplay.SideBefore(f), f)); after.add(play(t, ScrollReplay.SideAfter(f), f))
            }
            println("== sideways, ${if (whole) "one photo a page" else "several in a row"}, $kind: shows %.1f -> %.1f px, for nothing %.1f -> %.1f px".format(java.util.Locale.US,
                before.shows, after.shows, before.over * 1000 / before.movingMs, after.over * 1000 / after.movingMs))
            assertTrue("$kind, whole=$whole: shows ${before.shows} -> ${after.shows}", after.shows < before.shows * if (whole) 1.0 else 0.75)
            if (!whole) {
                println("  before ${before.line()}\n  after  ${after.line()}")
                assertTrue("$kind: distance ${before.mean} -> ${after.mean}", after.mean < before.mean)
            }
        }
    }

    /** Our overlay is seen ~25 ms after the moment it was drawn for (Redmi 13): drawing for that later moment must pay, for every kind of gesture. */
    @Test
    fun coversAreDrawnForTheMomentTheyAreSeen() {
        val groups = ScrollReplay.recordedGestures().groupBy { "phone, ${it.name}" } + ScrollReplay.handMade(12).groupBy { it.name }
        for ((kind, motions) in groups) {
            val now = Score(); val then = Score()
            for ((i, m) in motions.withIndex()) {
                val t = tape(m, 90, 700L + i); val f = first(t)
                now.add(play(t, ScrollReplay.Late(After(f), 25.0), f)); then.add(play(t, ScrollReplay.Late(After(f, lead = 25.0), 25.0), f))
            }
            println("== side lead, $kind\n  0  ${now.line()}\n  25 ${then.line()}")
            assertTrue("$kind: shows ${now.wholeShows} -> ${then.wholeShows}", then.wholeShows <= now.wholeShows + 0.5)
            assertTrue("$kind: distance ${now.mean} -> ${then.mean}", then.mean <= now.mean)
        }
    }

    /** The same under an app's own bars, which the board does not know: photos that were only ever seen cut come back covered too. */
    @Test
    fun coversComeBackUnderBars() {
        val before = Score(); val after = Score()
        for ((i, m) in ScrollReplay.thereAndBack(24).withIndex()) {
            val t = ScrollReplay.noFastScans(tape(m, 90, 900L + i, true), 6.9); val f = first(t)
            before.add(play(t, After(f), f)); after.add(play(t, After(f, remember = true), f))
        }
        println("== side bars\n  0 ${before.line()}\n  1 ${after.line()}")
        assertTrue("shows ${before.shows} -> ${after.shows}", after.shows < before.shows / 2)
    }

    /** Photos that were covered once and come back in a fast scroll ("1 to 2 seconds in sight", 0.6.8 on the user's phone): their covers come with them. */
    @Test
    fun coversComeBackWithTheirPhotos() {
        val before = Score(); val after = Score()
        for ((i, m) in ScrollReplay.thereAndBack(24).withIndex()) {
            val t = ScrollReplay.noFastScans(tape(m, 90, 900L + i), 6.9); val f = first(t)
            before.add(play(t, After(f), f)); after.add(play(t, After(f, remember = true), f))
        }
        println("== side remembered\n  0 ${before.line()}\n  1 ${after.line()}")
        assertTrue("shows ${before.shows} -> ${after.shows}", after.shows < before.shows / 2)
    }
}
