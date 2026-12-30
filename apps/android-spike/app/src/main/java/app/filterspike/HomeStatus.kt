package app.filterspike

import java.time.Instant
import java.time.ZoneId
import java.time.temporal.ChronoUnit

/** Where the filter stands, in the order the home screen checks it. */
enum class FilterStatus {
    NoConsent,
    ServiceOff,
    /** Switched on but not checking yet: the phone is bringing the service back, or the model is loading. */
    Starting,
    /** Switched on, but the phone stopped the service and did not bring it back. */
    ServiceKilled,
    /** The service runs without a model: nothing is checked. */
    ModelFailed,
    Running,
}

/** What still lets the phone stop the filter in the background, in the order the guides fix it. */
enum class BackgroundStep { None, Battery, Autostart }

/** How long ago the last check was, in the unit a person would say it in. */
data class SinceCheck(val span: Span, val n: Int = 0) {
    enum class Span { Moment, Minutes, Hours, Days }
}

/** One day's numbers: photos the classifier looked at, and how many of them it covered. */
data class DayNumbers(val day: Long, val checked: Int = 0, val covered: Int = 0) {
    /** These numbers if they are [today]'s, else the zeros of a new day. */
    fun on(today: Long): DayNumbers = if (day == today) this else DayNumbers(today)

    fun add(checked: Int, covered: Int) = copy(checked = this.checked + checked, covered = this.covered + covered)
}

/**
 * Whether the classifier is there: [Modesty] writes it when the service loads or closes the model, the home screen reads it, so that
 * it never says "active" without a model.
 */
object ModelState {
    /** null: loading, or not asked for yet. false: it could not be loaded. */
    @Volatile var ready: Boolean? = null
        private set
    /** The home screen, while it is open. Called on the thread that loads or closes the model. */
    @Volatile var onChange: (() -> Unit)? = null
    private var model: Any? = null

    fun loading() = set(null, null)
    fun loaded(model: Any) = set(model, true)
    fun failed() = set(null, false)
    /** Only the model in use counts: a service that was replaced closes its own late, after the new one was loaded. */
    fun closed(model: Any) = set(null, null, onlyIf = model)

    private fun set(model: Any?, ready: Boolean?, onlyIf: Any? = null) {
        synchronized(this) {
            if (onlyIf != null && this.model !== onlyIf) return
            this.model = model
            this.ready = ready
        }
        onChange?.invoke()
    }
}

/**
 * What the home screen says about the filter, from what Android and the service know.
 *
 * Pure (no android.*) so it runs in JVM unit tests.
 */
object HomeStatus {
    /** A stopped service may need this long to come back: ~50 s on HyperOS (phone, 17 Dec 2026). */
    const val RETURN_MS = 60_000L
    /** Where the phone does not bring it back (Xiaomi, Autostart off), only a switch turned on a moment ago is worth a wait. */
    const val CONNECT_MS = 3_000L

    /** How long to wait for the service before saying that it stopped. */
    fun patienceMs(comesBack: Boolean): Long = if (comesBack) RETURN_MS else CONNECT_MS

    /**
     * [connected]: the service runs. [model]: [ModelState.ready]. [downMs]: for how long the screen has seen it switched on but not
     * running. [comesBack]: the phone starts a stopped service again.
     */
    fun status(
        consented: Boolean,
        switchedOn: Boolean,
        connected: Boolean,
        model: Boolean?,
        downMs: Long,
        comesBack: Boolean,
    ): FilterStatus = when {
        !consented -> FilterStatus.NoConsent
        !switchedOn -> FilterStatus.ServiceOff
        !connected -> if (downMs < patienceMs(comesBack)) FilterStatus.Starting else FilterStatus.ServiceKilled
        model == true -> FilterStatus.Running
        model == false -> FilterStatus.ModelFailed
        else -> FilterStatus.Starting
    }

    /**
     * [autostart] = null: a phone without that switch, OR a Xiaomi phone whose hidden AppOps check returned null
     * (in that case [xiaomi] keeps the Autostart guide visible until [autostartConfirmed]).
     */
    fun backgroundStep(
        batteryFree: Boolean,
        autostart: Boolean?,
        xiaomi: Boolean = false,
        autostartConfirmed: Boolean = false,
    ): BackgroundStep = when {
        !batteryFree -> BackgroundStep.Battery
        autostart == false || (xiaomi && autostart == null && !autostartConfirmed) -> BackgroundStep.Autostart
        else -> BackgroundStep.None
    }

    /** null: never checked, or the clock was set back since. A day and more is counted in calendar days ("yesterday"). */
    fun sinceCheck(lastMs: Long, nowMs: Long, zone: ZoneId): SinceCheck? {
        val minutes = (nowMs - lastMs) / 60_000L
        return when {
            lastMs <= 0L || lastMs > nowMs + 60_000L -> null
            minutes < 1 -> SinceCheck(SinceCheck.Span.Moment)
            minutes < 60 -> SinceCheck(SinceCheck.Span.Minutes, minutes.toInt())
            minutes < 24 * 60 -> SinceCheck(SinceCheck.Span.Hours, (minutes / 60).toInt())
            else -> {
                fun day(ms: Long) = Instant.ofEpochMilli(ms).atZone(zone).toLocalDate()
                // A day with a clock change has 25 hours: never "0 days ago".
                SinceCheck(SinceCheck.Span.Days, ChronoUnit.DAYS.between(day(lastMs), day(nowMs)).toInt().coerceAtLeast(1))
            }
        }
    }

    /** Text size (dp) of a big number that has half a card's width: more digits, smaller. */
    fun numberSize(value: Int): Int = when (value.toString().length) {
        in 0..3 -> 52
        4 -> 44
        else -> 36
    }
}
