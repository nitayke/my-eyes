package app.filterspike

import app.filterspike.KeyboardHold.Act
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Which window events leave the covers in place ([KeyboardHold]). */
class KeyboardHoldTest {
    private val hold = KeyboardHold()

    @Test fun aKeyboardThatOpensSoonKeepsThem() {
        assertTrue(hold.window(1000, same = true, up = false))
        assertEquals(150, hold.wait(1000))
        assertEquals(Act.NOTHING, hold.keyboard(1095))
        assertEquals("not due any more", Act.NOTHING, hold.late(1150))
        assertEquals(1350, hold.wait(1150))
        hold.done()
        assertEquals("a scan came", Act.NOTHING, hold.late(2500))
    }

    @Test fun aKeyboardThatOpensLateBringsThemBack() {
        hold.window(1000, same = true, up = false)
        assertEquals(Act.CLEAR, hold.late(1150))
        assertEquals(Act.RESTORE, hold.keyboard(1380))
        assertEquals("once", Act.NOTHING, hold.keyboard(1400))
        assertEquals("no scan came", Act.CLEAR, hold.late(2500))
    }

    @Test fun anotherPageLosesThem() {
        hold.window(1000, same = true, up = false)
        assertEquals(Act.CLEAR, hold.late(1150))
        assertEquals("a keyboard much later has nothing to do with it", Act.NOTHING, hold.keyboard(2600))
        hold.done()
        assertFalse("another window", hold.window(4000, same = false, up = true))
        assertEquals(Act.NOTHING, hold.keyboard(4010))
    }

    @Test fun aKeyboardThatClosesKeepsThem() {
        assertTrue(hold.window(1000, same = true, up = true))
        assertEquals(1500, hold.wait(1000))
        assertEquals(Act.NOTHING, hold.keyboard(1014))
        assertEquals(Act.CLEAR, hold.late(2500))
    }

    @Test fun manyEventsDoNotMakeItLonger() {
        assertTrue(hold.window(1000, same = true, up = true))
        assertTrue(hold.window(1500, same = true, up = true))
        assertEquals(1000, hold.wait(1500))
        assertFalse(hold.window(2500, same = true, up = true))
    }

    @Test fun aPartOfTheWindowThatAppearsGetsMoreTime() {
        assertTrue(hold.window(1000, same = true, up = false, pane = true))
        assertEquals(350, hold.wait(1000))
        assertEquals(Act.NOTHING, hold.keyboard(1301))
        assertEquals(Act.NOTHING, hold.late(1350))
        hold.done()
        hold.window(5000, same = true, up = false)
        assertEquals("the next event starts anew", 150, hold.wait(5000))
    }

    @Test fun afterTheyWentTheSameWindowDoesNotBringThemBack() {
        hold.window(1000, same = true, up = false)
        hold.late(1150)
        assertFalse(hold.window(1200, same = true, up = false))
        assertEquals(Act.RESTORE, hold.keyboard(1250))
    }
}
