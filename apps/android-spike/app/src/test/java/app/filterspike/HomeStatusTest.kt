package app.filterspike

import java.time.ZoneId
import java.time.ZonedDateTime
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class HomeStatusTest {

    /** Everything is fine unless a test says otherwise. */
    private fun status(
        consented: Boolean = true,
        switchedOn: Boolean = true,
        connected: Boolean = true,
        model: Boolean? = true,
        downMs: Long = 0,
        comesBack: Boolean = true,
        paused: Boolean = false,
    ) = HomeStatus.status(consented, switchedOn, connected, model, downMs, comesBack, paused)

    @Test
    fun active_onlyWithALoadedModel() {
        assertEquals(FilterStatus.Running, status())
        assertEquals("still loading", FilterStatus.Starting, status(model = null))
        assertEquals("could not be loaded", FilterStatus.ModelFailed, status(model = false))
    }

    @Test
    fun consentAndTheSwitch_comeFirst() {
        assertEquals(FilterStatus.NoConsent, status(consented = false))
        assertEquals("consent withdrawn while the switch is off", FilterStatus.NoConsent, status(consented = false, switchedOn = false))
        assertEquals(FilterStatus.ServiceOff, status(switchedOn = false, connected = false))
        assertEquals("a model left from before says nothing", FilterStatus.ServiceOff, status(switchedOn = false, connected = false, model = true))
    }

    @Test
    fun aPause_isNotAFault() {
        assertEquals(FilterStatus.Paused, status(paused = true))
        assertEquals("the model may be loading meanwhile", FilterStatus.Paused, status(paused = true, model = null))
        assertEquals("a pause ends with the service", FilterStatus.ServiceOff, status(paused = true, switchedOn = false, connected = false))
        assertEquals("nothing is filtered without consent", FilterStatus.NoConsent, status(paused = true, consented = false))
    }

    @Test
    fun aStoppedService_getsAMinuteToComeBack() {
        assertEquals(FilterStatus.Starting, status(connected = false, downMs = 0))
        assertEquals("~50 s on HyperOS", FilterStatus.Starting, status(connected = false, downMs = 50_000))
        assertEquals(FilterStatus.ServiceKilled, status(connected = false, downMs = HomeStatus.RETURN_MS))
    }

    @Test
    fun withAutostartOff_nobodyWaitsForAServiceThatWillNotCome() {
        assertEquals("the switch was turned on a moment ago", FilterStatus.Starting, status(connected = false, downMs = 1_000, comesBack = false))
        assertEquals(FilterStatus.ServiceKilled, status(connected = false, downMs = HomeStatus.CONNECT_MS, comesBack = false))
    }

    @Test
    fun background_batteryFirstThenAutostart() {
        assertEquals(BackgroundStep.Battery, HomeStatus.backgroundStep(batteryFree = false, autostart = false))
        assertEquals("one more switch is left", BackgroundStep.Autostart, HomeStatus.backgroundStep(batteryFree = true, autostart = false))
        assertEquals(BackgroundStep.None, HomeStatus.backgroundStep(batteryFree = true, autostart = true))
        assertEquals("not a Xiaomi phone", BackgroundStep.None, HomeStatus.backgroundStep(batteryFree = true, autostart = null))
    }

    private val zone = ZoneId.of("Asia/Jerusalem")
    private fun at(day: Int, hour: Int, minute: Int = 0) = ZonedDateTime.of(2026, 12, day, hour, minute, 0, 0, zone).toInstant().toEpochMilli()
    private fun since(last: Long, now: Long) = HomeStatus.sinceCheck(last, now, zone)

    @Test
    fun lastCheck_inTheUnitAPersonWouldSay() {
        val now = at(24, 12)
        assertEquals(SinceCheck(SinceCheck.Span.Moment), since(now - 59_000, now))
        assertEquals(SinceCheck(SinceCheck.Span.Minutes, 1), since(now - 60_000, now))
        assertEquals(SinceCheck(SinceCheck.Span.Minutes, 59), since(at(24, 11, 1), now))
        assertEquals(SinceCheck(SinceCheck.Span.Hours, 1), since(at(24, 10, 1), now))
        assertEquals("last night", SinceCheck(SinceCheck.Span.Hours, 13), since(at(23, 23), now))
    }

    @Test
    fun lastCheck_countsDaysByTheCalendar() {
        assertEquals("yesterday", SinceCheck(SinceCheck.Span.Days, 1), since(at(23, 0, 5), at(24, 23)))
        assertEquals("46 hours, but the day before yesterday", SinceCheck(SinceCheck.Span.Days, 2), since(at(22, 2, 30), at(24, 1)))
        assertEquals(SinceCheck(SinceCheck.Span.Days, 7), since(at(17, 12), at(24, 12)))
    }

    @Test
    fun lastCheck_unknown() {
        assertNull("never checked", since(0, at(24, 12)))
        assertNull("the clock was set back", since(at(24, 12), at(23, 12)))
    }

    @Test
    fun dayNumbers_startAtZeroOnANewDay() {
        val yesterday = DayNumbers(day = 100, checked = 250, covered = 12)
        assertEquals(DayNumbers(100, 253, 13), yesterday.on(100).add(checked = 3, covered = 1))
        assertEquals(DayNumbers(101, 3, 1), yesterday.on(101).add(checked = 3, covered = 1))
        assertEquals("nothing was checked yet today", DayNumbers(101), yesterday.on(101))
    }

    @Test
    fun modelState_followsTheModelInUse() {
        val old = Any(); val new = Any()
        ModelState.loading(); assertNull(ModelState.ready)
        ModelState.loaded(old); assertEquals(true, ModelState.ready)
        ModelState.loading(); ModelState.loaded(new)
        ModelState.closed(old); assertEquals("closed late by the service that was replaced", true, ModelState.ready)
        ModelState.closed(new); assertNull(ModelState.ready)
        ModelState.failed(); assertEquals(false, ModelState.ready)
        ModelState.closed(new); assertEquals("nothing was loaded since", false, ModelState.ready)
        ModelState.loading()
    }

    @Test
    fun modelState_tellsTheHomeScreen() {
        var calls = 0
        ModelState.onChange = { calls++ }
        ModelState.loading(); ModelState.loaded(this); ModelState.closed(Any())
        ModelState.onChange = null
        ModelState.closed(this)
        assertEquals(2, calls)
    }

    @Test
    fun bigNumbers_getSmallerWithMoreDigits() {
        assertEquals(listOf(52, 52, 44, 36, 36), listOf(0, 999, 1_000, 10_000, 123_456).map { HomeStatus.numberSize(it) })
    }
}
