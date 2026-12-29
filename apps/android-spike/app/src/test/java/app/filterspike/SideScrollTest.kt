package app.filterspike

import app.filterspike.SideScroll.Heard
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Rows that scroll sideways: whose motion counts ([SideScroll]), and which covers go along ([CoverBoard.slide]). */
class SideScrollTest {
    private val still = CoverGlide(ScrollPath())
    private fun ask(name: String, l: Int, t: Int, r: Int, b: Int) = CoverBoard.Ask(name, intArrayOf(l, t, r, b))
    private fun CoverBoard<String>.at(name: String) = pieces.first { it.cover == name }

    /** The board with [side] at rest, as it is drawn at [now]. */
    private fun CoverBoard<String>.draw(side: SideScroll, now: Double) {
        val g = CoverGlide(side.path); g.start(now); still.start(now)
        frame(now, still, if (slides) g else null)
    }

    @Test fun onlyTheCoversInTheRowGoAlong() {
        val b = CoverBoard<String>(); val s = SideScroll()
        b.put(listOf(ask("row", 100, 500, 500, 900), ask("feed", 0, 1200, 1080, 2000), ask("wide", 0, 480, 1080, 920), ask("small below", 100, 1000, 300, 1200)), 0f, 0f, 0.0, soft = false)
        assertEquals(Heard.NEW, s.moved("a", 60, 1000.0))
        b.slide(null, s.before)
        assertTrue(b.slide(CoverBoard.Row(0, 480f, 1080, 920f), s.before))
        assertEquals(Heard.SAME, s.moved("a", 40, 1100.0))
        b.draw(s, 2000.0)
        assertEquals(0f, b.at("row").left, 1f); assertEquals(400f, b.at("row").right, 1f)
        assertEquals(500f, b.at("row").top, 1f)
        for (n in listOf("feed", "wide")) { assertEquals(0f, b.at(n).left, 0f); assertEquals(1080f, b.at(n).right, 0f) }
        assertEquals(100f, b.at("small below").left, 0f)
    }

    /** The next gesture moves another row: what the first one moved stays there. */
    @Test fun whatAnEarlierGestureMovedStaysThere() {
        val b = CoverBoard<String>(); val s = SideScroll()
        b.put(listOf(ask("one", 400, 500, 800, 900), ask("two", 400, 1200, 800, 1600)), 0f, 0f, 0.0, soft = false)
        s.moved("a", 100, 1000.0); b.slide(null, s.before); b.slide(CoverBoard.Row(0, 480f, 1080, 920f), s.before)
        assertEquals(Heard.NEW, s.moved("a", -50, 3000.0)); b.slide(null, s.before); b.slide(CoverBoard.Row(0, 1180f, 1080, 1620f), s.before)
        b.draw(s, 4000.0)
        assertEquals(300f, b.at("one").left, 1f); assertEquals(450f, b.at("two").left, 1f)
        // A scan finds them where they are drawn: the same covers, no jump.
        val was = b.at("one")
        b.put(listOf(ask("one", 300, 500, 700, 900), ask("two", 450, 1200, 850, 1600)), 0f, 0f, 4100.0, soft = true, x = s.x)
        b.draw(s, 4200.0)
        assertTrue(b.at("one") === was)
        assertEquals(300f, b.at("one").left, 1f); assertEquals(450f, b.at("two").left, 1f)
    }

    /** A swipe between tabs scrolls the strip of their names too, and that may be heard first. */
    @Test fun theStripOfTabNamesDoesNotCount() {
        val b = CoverBoard<String>(); val s = SideScroll()
        b.put(listOf(ask("photo", 100, 500, 500, 900)), 0f, 0f, 0.0, soft = false)
        assertEquals(Heard.NEW, s.moved("strip", 30, 1000.0))
        assertEquals(Heard.OTHER, s.moved("pager", 200, 1005.0))
        b.slide(null, s.before)
        assertFalse(b.slide(CoverBoard.Row(0, 100f, 1080, 200f), s.before)); s.nothingThere()
        assertEquals(Heard.OTHER, s.moved("strip", 10, 1100.0))
        assertEquals(Heard.NEW, s.moved("pager", 100, 1105.0))
        b.slide(null, s.before)
        assertTrue(b.slide(CoverBoard.Row(0, 200f, 1080, 2300f), s.before))
        assertEquals(300f, s.x - s.before, 0f)
        b.draw(s, 2000.0)
        assertEquals(0f, b.at("photo").left, 0f); assertEquals(200f, b.at("photo").right, 1f)   // cut at the row's end
        assertTrue(b.at("photo").cutLeft)
    }

    /** Redmi 13, a row of covered photos in Chrome: covers that stood still hid what came in, covers that go along left it open until the next scan. */
    @Test fun aRowThatIsCoveredAllAlongStaysCovered() {
        val b = CoverBoard<String>(); val s = SideScroll()
        b.put(listOf(ask("a", 0, 500, 340, 900), ask("b", 360, 500, 700, 900), ask("c", 720, 500, 1060, 900)), 0f, 0f, 0.0, soft = false)
        s.moved("r", 300, 1000.0); b.slide(null, s.before); b.slide(CoverBoard.Row(0, 480f, 1080, 920f), s.before)
        b.draw(s, 2000.0)
        assertEquals(420f, b.at("c").left, 1f); assertEquals(1080f, b.at("c").right, 0f)
        assertEquals(400f, b.at("b").right, 1f)
        // A scan finds that the next one needs no cover: nothing is held any more.
        b.put(listOf(ask("b", 60, 500, 400, 900), ask("c", 420, 500, 760, 900)), 0f, 0f, 2100.0, soft = true, x = s.x)
        s.moved("r", 20, 2150.0); b.draw(s, 4000.0)
        assertEquals(740f, b.at("c").right, 1f)
    }

    /** A photo that the end of the row cut is covered as it comes in, as wide as its neighbour. */
    @Test fun aPhotoThatComesInIsCovered() {
        val b = CoverBoard<String>(); val s = SideScroll()
        b.put(listOf(ask("whole", 200, 500, 700, 900), ask("cut", 800, 500, 1080, 900)), 0f, 0f, 0.0, soft = false)
        s.moved("a", 150, 1000.0); b.slide(null, s.before); b.slide(CoverBoard.Row(0, 480f, 1080, 920f), s.before)
        b.draw(s, 2000.0)
        assertEquals(650f, b.at("cut").left, 1f); assertEquals(1080f, b.at("cut").right, 1f)
        s.moved("a", 200, 1100.0); b.draw(s, 3000.0)
        assertEquals(450f, b.at("cut").left, 1f); assertEquals(950f, b.at("cut").right, 1f)
    }
}
