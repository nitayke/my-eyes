package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** What a frame shows behind the phone's own bars ([ScreenBars]). */
class ScreenBarsTest {
    private val white = -1
    private fun photo(x: Int, y: Int) = (0xFF shl 24) or ((x * 7 + y * 3) % 200 shl 16) or ((x + y * 5) % 180 shl 8) or (y * 2 % 200)

    /** 360 x 800, bars of 40 rows above and 20 below; [paint]: null = the page. */
    private fun frame(paint: (Int, Int) -> Int?) = CoverLook.Frame(IntArray(360 * 800) { paint(it % 360, it / 360) ?: white }, 360, 800)
    private val content = 40..780

    @Test fun aPhotoCutAtAPlainStatusBar() {
        val p = intArrayOf(0, 40, 360, 300)
        val s = ScreenBars.look(frame { x, y -> if (y in 40 until 300) photo(x, y) else null }, content, 5, listOf(p))
        assertTrue(s.plainTop); assertTrue(s.plainBottom)
        assertEquals("rows of the screen", 45, s.top); assertEquals(785, s.bottom)
    }

    @Test fun aPhotoThatShinesThroughIsNotHidden() {
        val p = intArrayOf(0, 40, 360, 300)
        assertFalse(ScreenBars.look(frame { x, y -> if (y < 300) photo(x, y) else null }, content, 0, listOf(p)).plainTop)
        // Only in one column of a grid.
        assertFalse(ScreenBars.look(frame { x, y -> if (y < 300 && x < 120) photo(x, y) else null }, content, 0, listOf(intArrayOf(0, 40, 120, 300))).plainTop)
        // Its upper part has one colour (a sky): that the rows above have it too says nothing.
        assertFalse(ScreenBars.look(frame { x, y -> if (y < 120) 0xFF306090.toInt() else if (y < 300) photo(x, y) else null }, content, 0, listOf(p)).plainTop)
    }

    @Test fun aWindowThatEndsAtTheBarHasNothingThere() {
        val s = ScreenBars.look(frame { x, y -> if (y < 300) photo(x, y) else null }, 0..800, 40, listOf(intArrayOf(0, 0, 360, 300)))
        assertTrue(s.plainTop); assertTrue(s.plainBottom)
    }
}
