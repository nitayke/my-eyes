package app.filterspike

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

/** What the covers leave free for the keyboard ([Keyboard]). */
class KeyboardTest {
    private val screen = intArrayOf(0, 0, 1080, 2460)
    private val keys = intArrayOf(0, 1600, 1080, 2460)

    @Test fun closedAndOpen() {
        assertTrue(Keyboard.area(emptyList(), screen, listOf(keys)).isEmpty())
        assertTrue("not drawn yet", Keyboard.area(listOf(intArrayOf(0, 2460, 1080, 2460)), screen, emptyList()).isEmpty())
        assertTrue(Keyboard.same(listOf(keys), Keyboard.area(listOf(keys), screen, emptyList())))
    }

    @Test fun aKeyboardThatTakesTheTouchesOfTheWholeScreenUncoversNothingMore() {
        val before = listOf(keys)
        assertSame(before, Keyboard.area(listOf(screen), screen, before))
        assertTrue(Keyboard.area(listOf(screen), screen, emptyList()).isEmpty())
        val wide = intArrayOf(0, 0, 2460, 1080)
        assertEquals("sideways it may fill the screen", 1, Keyboard.area(listOf(wide), wide, emptyList()).size)
    }

    @Test fun theBarUnderTheKeysBelongsToTheKeyboard() {
        assertArrayEquals("Redmi 13", intArrayOf(0, 1627, 1080, 2460), Keyboard.area(listOf(intArrayOf(0, 1627, 1080, 2328)), screen, emptyList()).single())
        val floating = intArrayOf(200, 1500, 900, 2300)
        assertArrayEquals(floating, Keyboard.area(listOf(floating), screen, emptyList()).single())
        val high = intArrayOf(0, 1200, 1080, 1900)
        assertArrayEquals("moved up", high, Keyboard.area(listOf(high), screen, emptyList()).single())
    }

    @Test fun theEyeStaysAboveTheKeyboard() {
        assertArrayEquals(intArrayOf(0, 1000, 1080, 1600), Keyboard.visible(intArrayOf(0, 1000, 1080, 2200), listOf(keys)))
        assertNull(Keyboard.visible(intArrayOf(0, 1700, 1080, 2200), listOf(keys)))
        val above = intArrayOf(0, 100, 1080, 900)
        assertArrayEquals(above, Keyboard.visible(above, listOf(keys)))
        assertArrayEquals(above, Keyboard.visible(above, emptyList()))
    }
}
