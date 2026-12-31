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

    @Test fun anOpeningKeyboardTakesItsPlaceAtOnce() {
        val o = Keyboard.Opening()
        fun at(top: Int) = listOf(intArrayOf(0, top, 1080, 2460))
        fun see(now: Long, real: List<IntArray>): Int? { o.seen(real, screen, now); return o.area(real, screen, now).singleOrNull()?.get(1) }
        // The first time nothing is known.
        o.expect(900); assertNull(see(900, emptyList()))
        assertEquals(2101, see(1000, at(2101))); assertEquals(1627, see(1300, at(1627)))
        // It closes: as the system tells.
        assertEquals(1879, see(5000, at(1879))); assertNull(see(5300, emptyList()))
        // Again: at the app's event already.
        o.expect(9000); assertEquals(1627, see(9000, emptyList()))
        assertEquals(1627, see(9260, at(2101)))
        assertEquals(1627, see(9500, at(1627)))
        assertEquals("closing", 1879, see(12000, at(1879))); assertNull(see(12100, emptyList()))
        // Something else opened, no keyboard.
        o.expect(20000); assertEquals(1627, see(20100, emptyList())); assertNull(see(20350, emptyList()))
        // Higher than last time, and floating.
        assertEquals(1500, see(30000, at(1500))); assertNull(see(31000, emptyList()))
        o.expect(40000)
        assertEquals(700, see(40010, listOf(intArrayOf(200, 700, 900, 1500))))
    }

    /** The service looks again after [Keyboard.Opening.wait]. 24af324 waited for ever anew from its first look on, and hung the service (Redmi 13). */
    @Test fun nothingIsAwaitedWithoutAKeyboard() {
        val o = Keyboard.Opening()
        for (now in listOf(0L, 1L, 135_560_907L)) assertEquals(0L, o.wait(now))
        o.seen(emptyList(), screen, 1000); assertEquals(0L, o.wait(1000))
        o.expect(2000); assertEquals(350L, o.wait(2000)); assertEquals("due once", 0L, o.wait(2350))
        o.seen(listOf(keys), screen, 3000); assertEquals(600L, o.wait(3000))
        o.seen(listOf(keys), screen, 3500); assertEquals("does not start again", 100L, o.wait(3500)); assertEquals(0L, o.wait(3600))
        o.expect(3700); assertEquals("it is up already", 0L, o.wait(3700))
        o.seen(emptyList(), screen, 5000); assertEquals(0L, o.wait(5000))
    }

    @Test fun theEyeStaysAboveTheKeyboard() {
        assertArrayEquals(intArrayOf(0, 1000, 1080, 1600), Keyboard.visible(intArrayOf(0, 1000, 1080, 2200), listOf(keys)))
        assertNull(Keyboard.visible(intArrayOf(0, 1700, 1080, 2200), listOf(keys)))
        val above = intArrayOf(0, 100, 1080, 900)
        assertArrayEquals(above, Keyboard.visible(above, listOf(keys)))
        assertArrayEquals(above, Keyboard.visible(above, emptyList()))
    }
}
