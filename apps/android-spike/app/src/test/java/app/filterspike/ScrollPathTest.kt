package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Where the content is between two scroll events ([ScrollPath]). */
class ScrollPathTest {
    /** Events every 113 ms from [from], each with one of [moves]. */
    private fun path(vararg moves: Int, from: Double = 1000.0) = ScrollPath().also { p ->
        var y = 0f
        moves.forEachIndexed { i, m -> y += m; p.moved(y, m.toFloat(), from + i * 113) }
    }

    @Test
    fun goesOnBetweenTwoEvents() {
        val p = path(200, 200, 200, 200)
        val last = 1000.0 + 3 * 113
        assertEquals(800f, p.offset(last), 0.5f)
        assertEquals(800f + 100, p.offset(last + 56.5), 25f)
        assertEquals(800f + 175, p.offset(last + 113), 35f)
        assertTrue(p.moving(last + 113))
    }

    @Test
    fun aFlingThatSlowsDownIsForetoldSlower() {
        val even = path(200, 200, 200, 200).offset(1000.0 + 4 * 113) - 800
        val slowing = path(400, 320, 250, 200)
        assertTrue(slowing.offset(1000.0 + 4 * 113) - 1170 < even)
        assertTrue(slowing.offset(1000.0 + 4 * 113) - 1170 > 100)
    }

    @Test
    fun noEventWhenOneWasDueMeansItStandsWhereTheLastOneSaid() {
        val p = path(300, 300)
        val last = 1113.0
        assertTrue(p.offset(last + 100) > 700)
        assertEquals(600f, p.offset(last + ScrollPath.SURE_MS), 0f)
        assertFalse(p.moving(last + ScrollPath.SURE_MS))
        assertEquals(0f, p.slack(last + ScrollPath.SURE_MS).on, 0f)
    }

    @Test
    fun theOtherWay() {
        val p = path(-200, -200)
        assertTrue(p.offset(1113.0 + 60) < -450)
        assertEquals(-1, p.slack(1113.0 + 60).sign)
    }

    @Test
    fun aFingerDownStopsTheFling() {
        val p = path(300, 300, 300)
        val last = 1226.0
        p.held(last + 30)
        assertEquals(p.offset(last + 30), p.offset(last + 100), 0.01f)
        // On standing content it is only a touch.
        val still = path(300, 300)
        still.held(1113.0 + 500)
        still.moved(900f, 300f, 1113.0 + 700)
        assertTrue(still.offset(1113.0 + 760) > 1000)
    }

    @Test
    fun knowsWhereTheContentWasAMomentAgo() {
        val p = path(100, 300, 200)
        assertEquals(100f, p.offset(1000.0, 1300.0), 0.5f)
        assertEquals(400f, p.offset(1113.0, 1300.0), 0.5f)
        val half = p.offset(1056.0, 1300.0)
        assertTrue("$half", half in 200f..300f)
        // Never beyond the two samples around it.
        for (t in 1113..1226) assertTrue(p.offset(t.toDouble(), 1300.0) in 399.9f..600.1f)
    }

    @Test
    fun aPauseBeforeAMotionIsNotPartOfIt() {
        val p = path(100)
        p.moved(400f, 300f, 3000.0)
        assertEquals(100f, p.offset(2000.0, 3000.0), 0.01f)
        assertEquals(100f, p.offset(3000.0 - ScrollPath.STEP_MS, 3000.0), 0.01f)
        assertTrue(p.offset(2950.0, 3000.0) in 150f..350f)
    }

    @Test
    fun twoReportsOfOneMomentAreOneSample() {
        val p = path(200, 200)
        p.moved(420f, 20f, 1114.0)
        assertEquals(420f, p.offset(1114.0 + ScrollPath.SURE_MS), 0f)
        assertTrue("no jump from a tiny gap", p.offset(1113.0 + 60) < 420 + 200)
    }

    @Test
    fun wobblesOnlyWhileItMoves() {
        val p = path(200, 200, 200)
        assertTrue(p.wobble(1150.0, 1230.0) > 20)
        assertEquals(0f, p.wobble(5000.0, 5100.0), 0f)
        assertEquals(0f, ScrollPath().wobble(5000.0, 5100.0), 0f)
    }

    @Test
    fun canBeToldToStandAtTheLastEvent() {
        val p = path(200, 200, 200).also { it.foretell = false }
        assertEquals(600f, p.offset(1226.0 + 80), 0f)
    }
}
