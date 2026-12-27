package app.filterspike

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StopNoticeTest {

    private fun due(consented: Boolean = true, ranBefore: Boolean = true, running: Boolean = false, told: Boolean = false) =
        StopNotice.isDue(consented, ranBefore, running, told)

    @Test
    fun aStop_isSaidOnce() {
        assertTrue(due())
        assertFalse("said already", due(told = true))
        assertFalse("it came back by itself", due(running = true))
    }

    @Test
    fun whoeverNeverUsedTheFilter_hearsNothing() {
        assertFalse("the setup was never finished", due(ranBefore = false))
        assertFalse("the consent was withdrawn", due(consented = false))
    }

    @Test
    fun whoeverTurnedItOffHere_knows() {
        val now = 1_000_000_000L
        assertTrue(StopNotice.userKnows(now - 60_000L, now, switchedOn = false))
        assertFalse("only looked at the settings", StopNotice.userKnows(now - 60_000L, now, switchedOn = true))
        assertFalse("hours ago", StopNotice.userKnows(now - 3 * 60 * 60_000L, now, switchedOn = false))
        assertFalse("never", StopNotice.userKnows(0L, now, switchedOn = false))
        assertFalse("the clock was set back", StopNotice.userKnows(now + 60_000L, now, switchedOn = false))
    }
}
