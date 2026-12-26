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
        assertEquals("the lower edge is still on its way", 1500, p.bottom.toInt())
        var t = 416.0
        while (board.frame(t, glide)) t += 16
        p = board.pieces.single()
        assertEquals(listOf(0, 480, 1000, 1440), p.edges())
        assertTrue("took until $t", t < 1100)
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
}
