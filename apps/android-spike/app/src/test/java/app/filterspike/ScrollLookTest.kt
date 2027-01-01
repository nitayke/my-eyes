package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ScrollLookTest {
    @Test fun somethingNewIsInSightAndAndroidIsReady() = assertEquals(0L, ScrollLook.wait(80f, 60f, 2f, 0))
    @Test fun backwardsCountsToo() = assertEquals(0L, ScrollLook.wait(-80f, 60f, -2f, 0))
    @Test fun onlyAndroidsIntervalHoldsItBack() = assertEquals(200L, ScrollLook.wait(80f, 60f, 2f, 200))
    @Test fun theGestureJustBegan() = assertEquals(25L, ScrollLook.wait(10f, 60f, 2f, 0))
    @Test fun theLongerWaitCounts() = assertEquals(90L, ScrollLook.wait(10f, 60f, 2f, 90))
    @Test fun tooSlowToForetell() = assertNull(ScrollLook.wait(10f, 60f, 0.1f, 0))
    @Test fun nothingMoves() = assertNull(ScrollLook.wait(0f, 60f, 0f, 0))
}
