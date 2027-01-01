package app.filterspike

import app.filterspike.CoverBoard.Ask
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Covers from one scan to the next ([CoverBoard]). */
class CoverBoardTest {
    private val path = ScrollPath()
    private val glide = CoverGlide(path).apply { start(0.0) }
    private val board = CoverBoard<String> { a, b -> a.first() == b.first() }

    private fun put(now: Double, vararg asks: Ask<String>, wobble: Float = 0f, soft: Boolean = true) {
        board.put(asks.toList(), 0f, wobble, now, soft)
        board.frame(now, glide)
    }
    private fun ask(top: Int, bottom: Int, id: String = "a", left: Int = 0, right: Int = 1000, openTop: Boolean = false, openBottom: Boolean = false) =
        Ask(id, intArrayOf(left, top, right, bottom), openTop, openBottom)
    private fun CoverBoard.Piece<String>.edges() = listOf(left, top, right, bottom).map { it.toInt() }

    @Test
    fun aNewCoverIsWholeAndOpaqueAtOnce() {
        put(100.0, ask(500, 1500))
        val p = board.pieces.single()
        assertEquals(listOf(0, 500, 1000, 1500), p.edges())
        assertEquals(1f, p.alpha, 0f)
        assertFalse(board.frame(116.0, glide))
    }

    @Test
    fun theSamePhotoAFewPixelsOffWhileItMovesStaysWhereItIs() {
        put(100.0, ask(500, 1500))
        put(400.0, ask(509, 1493), wobble = 20f)
        assertEquals(listOf(0, 500, 1000, 1500), board.pieces.single().edges())
        assertFalse(board.frame(416.0, glide))
    }

    @Test
    fun anExactBoxGrowsAtOnceAndShrinksSoftly() {
        put(100.0, ask(500, 1500), wobble = 20f)
        put(400.0, ask(480, 1440))
        var p = board.pieces.single()
        assertEquals(480, p.top.toInt())
        assertTrue("the lower edge is still on its way, at ${p.bottom}", p.bottom >= 1500)
        var t = 416.0
        while (board.frame(t, glide)) t += 16
        p = board.pieces.single()
        assertEquals(listOf(0, 480, 1000, 1440), p.edges())
        assertTrue("took until $t", t < 1100)
    }

    @Test
    fun aBoxMeasuredInMotionGetsRoomUntilAnExactOneComes() {
        put(100.0, ask(500, 1500), wobble = 40f)
        val p = board.pieces.single()
        assertEquals("up and down only, from the first frame on", listOf(0, 488, 1000, 1512), p.edges())
        assertFalse(board.frame(116.0, glide))
        put(400.0, ask(500, 1500))
        var t = 416.0
        while (board.frame(t, glide)) t += 16
        assertEquals(listOf(0, 500, 1000, 1500), p.edges())
        // The same screen seen again, at rest, says that too.
        board.clear()
        put(700.0, ask(500, 1500), wobble = 40f)
        board.confirm()
        t = 716.0
        while (board.frame(t, glide)) t += 16
        assertEquals(listOf(0, 500, 1000, 1500), board.pieces.single().edges())
        // Where the screen ends it needs none: the photo goes on there anyhow.
        board.clear()
        put(1000.0, ask(1500, 2400, openBottom = true), wobble = 40f)
        assertEquals(listOf(0, 1488, 1000, 2400), board.pieces.single().edges())
    }

    @Test
    fun aCoverThatIsNotNeededAnyMoreFadesOut() {
        put(100.0, ask(500, 1500), ask(1600, 2200, "b"))
        put(400.0, ask(500, 1500))
        assertEquals(2, board.pieces.size)
        assertTrue(board.pieces.first().leaving)
        assertTrue(board.frame(400 + CoverBoard.FADE_MS / 2, glide))
        assertEquals(0.5f, board.pieces.first().alpha, 0.01f)
        board.frame(400 + CoverBoard.FADE_MS, glide)
        assertEquals("a", board.pieces.single().cover)
    }

    @Test
    fun withoutAnimationsItGoesAtOnce() {
        put(100.0, ask(500, 1500))
        put(400.0, soft = false)
        assertTrue(board.pieces.isEmpty())
    }

    @Test
    fun aPhotoThatIsFoundAgainWhileItsCoverFadesIsOpaqueAtOnce() {
        put(100.0, ask(500, 1500))
        put(400.0)
        board.frame(450.0, glide)
        assertTrue(board.pieces.single().alpha < 1f)
        put(460.0, ask(502, 1500))
        assertEquals(1f, board.pieces.single().alpha, 0f)
        assertFalse(board.pieces.single().leaving)
    }

    @Test
    fun aPhotoThatIsStillComingInIsCoveredAsItComes() {
        put(100.0, ask(2000, 2300, openBottom = true))
        path.moved(400f, 400f, 200.0)
        glide.frame(200.0); board.frame(200.0, glide)
        var p = board.pieces.single()
        assertTrue("covered down to ${p.bottom}", p.bottom >= 2300)          // the edge of the screen, though the photo moved up by 400
        assertTrue(p.top <= 1600)
        // ... but not farther than photos are high.
        path.moved(3000f, 2600f, 313.0)
        glide.frame(313.0); board.frame(313.0, glide)
        p = board.pieces.single()
        assertEquals(1250f, p.bottom - p.top, 260f)
    }

    @Test
    fun twoPhotosKeepTheirOwnCovers() {
        put(100.0, ask(100, 500, "a", 0, 500), ask(100, 500, "b", 500, 1000))
        val before = board.pieces.map { it.cover to it }.toMap()
        put(400.0, ask(102, 503, "b2", 502, 1000), ask(99, 500, "a2", 0, 498), wobble = 5f)
        assertEquals(setOf("a2", "b2"), board.pieces.map { it.cover }.toSet())
        assertTrue(board.pieces.first { it.cover == "a2" } === before.getValue("a"))
    }

    /** The content goes on to [y]; the scan after it finds [asks] there. */
    private fun scrollTo(y: Float, at: Double, vararg asks: Ask<String>) {
        path.moved(y, y - path.offset(at - 1), at)
        board.put(asks.toList(), y, 0f, at + 400, soft = true)
        glide.frame(at + 400); board.frame(at + 400, glide)
    }

    @Test
    fun aPlayerAboveAListStaysCovered() {
        put(100.0, ask(100, 700, "v1"))
        scrollTo(300f, 1000.0, ask(100, 700, "v2"))
        assertEquals(listOf(0, 100, 1000, 700), board.pieces.single().edges())
        assertTrue(board.pieces.single().fixed)
        // The list goes on: the cover does not move with it any more.
        path.moved(900f, 600f, 3000.0)
        glide.frame(3010.0); board.frame(3010.0, glide)
        assertEquals(listOf(0, 100, 1000, 700), board.pieces.single().edges())
        // The player was closed: its cover goes with the next scan.
        scrollTo(1000f, 4000.0)
        assertTrue(board.pieces.single().leaving)
    }

    @Test
    fun anotherPhotoAtTheSamePlaceIsNotAPlayer() {
        put(100.0, ask(100, 700, "a"))
        scrollTo(700f, 1000.0, ask(100, 700, "b"))
        assertFalse(board.pieces.last().fixed)
        assertEquals(listOf(0, 100, 1000, 700), board.pieces.last().edges())
    }

    @Test
    fun learnsWhereABarOfTheAppCutsPhotos() {
        put(100.0, ask(1800, 2240))
        scrollTo(200f, 1000.0, ask(1600, 2240))       // the photo's lower edge stayed: a bar is there
        path.moved(500f, 300f, 3000.0)
        glide.frame(3000.0); board.frame(3000.0, glide)
        val p = board.pieces.single()
        assertTrue("covered down to ${p.bottom}", p.bottom >= 2240)
        assertTrue(p.top <= 1300)
    }

    @Test
    fun aCoverKeepsTheLookOfItsFirstScan() {
        put(100.0, ask(500, 1500, "a1"))
        put(400.0, ask(504, 1490, "a2"))
        val p = board.pieces.single()
        assertEquals("a2", p.cover)
        assertEquals("a1", p.dress)
        assertEquals("the surface lies still on the photo", 500f, p.dressTop, 0f)
        assertEquals(0f, p.before, 0f)
    }

    @Test
    fun whenMuchMoreOfThePhotoIsSeenTheLookChangesOverSoftly() {
        put(100.0, ask(2000, 2300, "a1", openBottom = true))
        put(400.0, ask(1700, 2300, "a2", openBottom = true))
        val p = board.pieces.single()
        assertEquals("a2", p.dress); assertEquals("a1", p.former)
        assertEquals(1f, p.before, 0f)
        assertEquals(1700f, p.dressTop, 0f); assertEquals(2000f, p.formerTop, 0f)
        assertTrue(board.frame(400 + CoverBoard.SETTLE_MS / 2, glide))
        assertEquals(0.5f, p.before, 0.01f)
        assertEquals("opaque all along", 1f, p.alpha, 0f)
        var t = 420.0 + CoverBoard.SETTLE_MS
        while (board.frame(t, glide)) t += 16
        assertEquals(0f, p.before, 0f); assertEquals(null, p.former)
    }

    @Test
    fun aNewCoverStartsWithThePhotosColoursWhenAsked() {
        board.put(listOf(ask(500, 1500)), 0f, 0f, 100.0, soft = true, melt = true)
        assertTrue(board.frame(100.0, glide))
        val p = board.pieces.single()
        assertEquals(1f, p.before, 0f); assertEquals(null, p.former); assertEquals(1f, p.alpha, 0f)
        assertFalse(board.frame(100 + CoverBoard.SETTLE_MS, glide))
        assertEquals(0f, p.before, 0f)
        // Without: the final look at once, and nothing moves.
        board.clear()
        put(1000.0, ask(500, 1500))
        assertEquals(0f, board.pieces.single().before, 0f)
        assertFalse(board.frame(1016.0, glide))
    }

    /** A photo of 1000 px that goes up under the bar at 100: seen by a scan at every offset, as [plain] shows the bar. */
    private fun passes(vararg offsets: Int, plain: Boolean, top: Int = 100, cutAt: Int = 100): CoverBoard.Piece<String> {
        var t = 0.0
        for (o in offsets) {
            t += 300
            val rect = intArrayOf(0, maxOf(cutAt, 400 - o), 1000, 1400 - o)
            path.moved(o.toFloat(), 0f, t)
            board.put(listOf(Ask("a", rect, openTop = rect[1] == cutAt)), o.toFloat(), 0f, t, soft = true, bars = ScreenBars.Seen(top, 2400, plain, true))
        }
        board.frame(t, glide)
        return board.pieces.single()
    }

    @Test
    fun aCoverGoesUnderTheStatusBarWithItsPhoto() {
        assertEquals("not known yet", CoverBoard.NO_TOP, passes(0, 350, plain = true).from)
        board.clear()
        assertEquals("cut at the same row while its lower edge went on", 100, passes(0, 350, 500, plain = true).from)
    }

    @Test
    fun aBarThatThePhotoMayShineThroughHidesNothing() {
        assertEquals(CoverBoard.NO_TOP, passes(0, 350, 500, plain = false).from)
        board.clear()
        // Learned, and then something is seen there after all.
        passes(0, 350, 500, plain = true)
        board.put(listOf(ask(100, 700, openTop = true)), 700f, 0f, 1200.0, soft = true, bars = ScreenBars.Seen(100, 2400, false, true))
        board.frame(1200.0, glide)
        assertEquals(CoverBoard.NO_TOP, board.pieces.single().from)
        board.clear()
        // A bar of the app, further down: it may go away while the content scrolls.
        assertEquals(CoverBoard.NO_TOP, passes(0, 250, 400, plain = true, cutAt = 250).from)
    }

    @Test
    fun aCoverEndsWhereItsListEnds() {
        put(100.0, ask(300, 900, "a"), ask(2050, 2200, "b"))
        board.within(200, 2000)
        board.frame(116.0, glide)
        val (a, b) = board.pieces.sortedBy { it.top }
        assertEquals(200, a.from); assertEquals(2000, a.until)
        assertEquals("a photo outside the list has nothing to do with it", CoverBoard.NO_TOP, b.from)
        board.within()
        board.frame(132.0, glide)
        assertEquals(CoverBoard.NO_TOP, a.from); assertEquals(CoverBoard.NO_BOTTOM, a.until)
    }

    @Test
    fun aCoverBehindASheetStandsStillWhileTheSheetScrolls() {
        fun photo() = Ask("photo", intArrayOf(0, 300, 1000, 900), openBottom = true, still = true)
        board.put(listOf(photo(), ask(1200, 1500, "sheet")), 0f, 0f, 100.0, soft = true)
        board.frame(100.0, glide)
        path.moved(200f, 200f, 150.0)
        glide.frame(400.0)
        board.frame(400.0, glide)
        val behind = board.pieces.single { it.fixed }
        assertEquals(listOf(0, 300, 1000, 900), behind.edges())
        assertTrue("no round corner where the sheet cuts it", behind.cutBottom)
        assertEquals(1000, board.pieces.single { !it.fixed }.top.toInt())
        // The next scan of the sheet asks for the same cover again.
        board.put(listOf(photo(), ask(1000, 1300, "sheet")), 200f, 0f, 450.0, soft = true)
        board.frame(450.0, glide)
        assertTrue(behind === board.pieces.single { it.fixed && !it.leaving })
        assertEquals(2, board.pieces.size)
        // The sheet closed, and the scan of the app's own screen finds the photo as usual.
        board.put(listOf(ask(300, 900, "photo")), 0f, 0f, 900.0, soft = false)
        board.frame(900.0, glide)
        assertEquals(1, board.pieces.size)
    }

    // ---- covers whose photos are off the screen

    private fun far(now: Double, y: Float, vararg asks: Ask<String>, wobble: Float = 0f) { board.screen = 2400; board.put(asks.toList(), y, wobble, now, soft = true) }
    private fun at(now: Double, y: Float) { path.moved(y, 0f, now - 1000); glide.start(now); board.frame(now, glide) }

    @Test
    fun aCoverComesBackWithItsPhoto() {
        far(100.0, 0f, ask(500, 1500)); at(1100.0, 0f)
        far(2000.0, 5000f, ask(300, 900, "b")); at(3000.0, 5000f)
        assertEquals(listOf("b"), board.pieces.map { it.cover })
        at(5000.0, 400f)
        assertEquals(listOf(0, 100, 1000, 1100), board.pieces.first { it.cover == "a" }.edges())
        // The scan there does not ask for it, but finds the other photo of that place: it was a mistake, and goes.
        far(5100.0, 400f, ask(1200, 1900, "c")); board.frame(5400.0, glide); board.frame(5600.0, glide)
        assertTrue(board.pieces.none { it.cover == "a" })
    }

    @Test
    fun aFastScanThatMissesAPhotoDoesNotUncoverIt() {
        far(100.0, 0f, ask(500, 1500))
        far(500.0, 300f, wobble = 100f); at(1500.0, 300f)
        assertEquals(200, board.pieces.single().edges()[1]); assertFalse(board.pieces.single().leaving)
        far(2000.0, 300f)
        assertTrue("a look at rest decides", board.pieces.single().leaving)
    }

    @Test
    fun anotherPageForgetsWhatWasOffTheScreen() {
        far(100.0, 0f, ask(500, 1500)); far(600.0, 5000f, ask(300, 900, "b"))
        assertTrue(board.remembers)
        far(900.0, 5000f, ask(1400, 2200, "x"))
        assertFalse(board.remembers)
    }

    @Test
    fun aPhotoThatTheUserOpenedDoesNotComeBack() {
        far(100.0, 0f, ask(500, 1500)); far(600.0, 5000f, ask(300, 900, "b"))
        board.forget { it == "a" }
        assertFalse(board.remembers)
    }

    @Test
    fun aCoverThatIsReadyEarlyComesBesideTheOthersAndTheScanKeepsIt() {
        put(100.0, ask(100, 400))
        assertTrue(board.add(ask(500, 1500, "b"), 0f, 0f, 300.0))
        assertFalse("its photo is covered", board.add(ask(505, 1495, "b"), 0f, 0f, 301.0))
        board.frame(316.0, glide)
        assertEquals(listOf(listOf(0, 100, 1000, 400), listOf(0, 500, 1000, 1500)), board.pieces.map { it.edges() })
        val early = board.pieces[1]
        put(360.0, ask(100, 400), ask(500, 1500, "b"))
        assertEquals(2, board.pieces.size)
        assertTrue(board.pieces.any { it === early })
    }

    @Test
    fun anEarlyCoverThatTheScanDoesNotAskForGoes() {
        board.add(ask(500, 1500), 0f, 0f, 100.0)
        put(150.0)
        board.frame(400.0, glide)
        assertTrue(board.pieces.isEmpty())
    }

    @Test
    fun aPhotoThatWasOnlySeenCutComesBackWithItsLowerEndFirst() {
        board.screen = 2400
        put(100.0, ask(1900, 2400, openBottom = true))
        scrollTo(3300f, 400.0)                       // the photo, up to 1250 px high, is above the screen
        assertTrue(board.pieces.none { it.bottom > 0 && !it.leaving })
        path.moved(3000f, -300f, 900.0); glide.frame(1300.0); board.frame(1300.0, glide)
        assertTrue("its lower end is in sight: ${board.pieces.map { it.edges() }}", board.pieces.any { it.bottom >= 140 })
    }

    @Test
    fun noCoverStaysOverAnAppsBarAtRestAndItComesBackWithItsPhoto() {
        board.screen = 2400
        put(100.0, ask(600, 1600), ask(1700, 2300, "b"))
        scrollTo(1400f, 400.0, ask(300, 900, "b"))       // the last 200 px of the first are under the app's bar
        var t = 816.0
        while (board.frame(t, glide)) t += 16
        assertEquals(listOf("b"), board.pieces.map { it.cover })
        path.moved(1200f, -200f, t + 300); glide.frame(t + 700); board.frame(t + 700, glide)
        assertEquals(setOf("a", "b"), board.pieces.map { it.cover }.toSet())
    }
}
