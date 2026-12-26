package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** The offsets that covers are drawn with ([CoverGlide]). */
class CoverGlideTest {
    private val path = ScrollPath()
    private val glide = CoverGlide(path)

    @Test
    fun standsStillWhenNothingMoves() {
        glide.start(1000.0)
        assertFalse(glide.frame(1016.0))
        assertEquals(0f, glide.top, 0f); assertEquals(0f, glide.bottom, 0f)
    }

    @Test
    fun comesToRestExactlyOnThePhotoAndStops() {
        glide.start(1000.0)
        path.moved(300f, 300f, 1100.0); path.moved(500f, 200f, 1213.0)
        var t = 1216.0
        while (glide.frame(t) && t < 5000) t += 16
        assertTrue("stopped at $t", t < 1213 + ScrollPath.SURE_MS + 700)
        assertEquals(500f, glide.top, 0f); assertEquals(500f, glide.bottom, 0f)
        assertFalse(glide.frame(t + 16))
    }

    @Test
    fun bothEdgesHideThePhotoWhenTheGuessIsWrong() {
        glide.start(1000.0)
        path.moved(300f, 300f, 1100.0); path.moved(600f, 300f, 1213.0)
        glide.frame(1216.0); glide.frame(1280.0)
        // The upper edge goes farther up than the content is thought to be, the lower one not as far.
        assertTrue(glide.top > glide.middle && glide.middle > glide.bottom)
    }

    @Test
    fun aCorrectionNeverPullsAnEdgeInAtOnce() {
        glide.start(1000.0)
        path.moved(400f, 400f, 1100.0); path.moved(800f, 400f, 1213.0)
        var t = 1216.0
        while (t < 1330) { glide.frame(t); t += 16 }
        val top = glide.top
        assertTrue(top > 1100)
        // The finger had stopped right after the last report: far less than foretold.
        path.moved(830f, 30f, 1326.0)
        glide.frame(t)
        assertTrue("the edge fell from $top to ${glide.top}", glide.top > top - 80)
        assertTrue(glide.bottom <= 830f + 40)
    }
}
