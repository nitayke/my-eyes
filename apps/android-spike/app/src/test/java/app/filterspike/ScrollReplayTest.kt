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
                // The median (line() sorted them): in a row that is covered all along, the outermost cover reaches to the row's end on purpose, far from its photo's edge.
                fun Score.usual() = off[off.size / 2]
                assertTrue("$kind: distance ${before.usual()} -> ${after.usual()}", after.usual() <= before.usual() + 2)   // 2 px: a stopped fling stands most of the time
            }
        }
    }

    /** Chrome tells each scroll twice, and late: where the page is, between two distances, keeps the covers nearer. */
    @Test
    fun thePositionOfAPageInChromeHelps() {
        val motions = ScrollReplay.recordedGestures() + ScrollReplay.handMade(12)
        fun run(positions: Int, lag: Long, lead: Int, frame: Int, draw: Double = 40.0): Score {
            val s = Score()
            for ((i, m) in motions.withIndex()) {
                val (t, pages) = ScrollReplay.webEvents(tape(m, 90, 500L + i), 900L + i); val f = first(t)
                s.add(play(t, ScrollReplay.Web(f, pages, positions, lag, lead, frame, draw), f))
            }
            println("== chrome, pos=$positions lag=$lag lead=$lead frame=$frame draw=$draw: ${s.line()}")
            return s
        }
        val before = run(0, 20, 0, 0); val place = run(0, 20, 0, 50); val now = run(1, 20, 0, 50); run(1, 20, 40, 50)
        assertTrue("the frame of a screenshot: ${before.wholeShows} -> ${place.wholeShows}", place.wholeShows < before.wholeShows && place.mean < before.mean)
        assertTrue("the page's position: ${place.wholeShows} -> ${now.wholeShows}", now.wholeShows < place.wholeShows && now.mean < place.mean)
    }
}
