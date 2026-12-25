package app.filterspike

import android.content.Context
import android.content.SharedPreferences
import java.time.LocalDate
import java.util.concurrent.atomic.AtomicInteger

/**
 * The home screen's signs of life, kept on the phone only (never uploaded, never logged per app): photos checked and
 * covered today, when the last check was, and days in a row the filter ran. A photo counts when it is classified fresh, so
 * the same photo seen again from the cache is not counted twice; scrolling far back may count it again. Written by the
 * service, read by the home screen (same process: the home screen listens for changes and rolls the numbers up live).
 */
object Stats {
    const val FILE = "stats"
    private const val DAY = "day"            // epoch day of [CHECKED] and [COVERED]
    private const val CHECKED = "checked"
    private const val COVERED = "covered"
    private const val LAST_CHECK = "lastCheck"   // epoch ms
    private const val LAST_ACTIVE = "lastActive"
    private const val STREAK = "streak"
    private const val SAVE_EVERY_MS = 60_000L

    @Volatile private var markedDay = -1L
    /** Photos checked since the file was last written, and the time of the last check, both exact while the process lives. */
    private val unsaved = AtomicInteger()
    @Volatile private var checkedAt = 0L

    fun prefs(c: Context): SharedPreferences = c.getSharedPreferences(FILE, Context.MODE_PRIVATE)

    private fun today() = LocalDate.now().toEpochDay()

    private fun numbers(sp: SharedPreferences) =
        DayNumbers(sp.getLong(DAY, -1), sp.getInt(CHECKED, 0), sp.getInt(COVERED, 0)).on(today())

    /** One more photo was classified ([ScoreCache.put]). */
    fun photoChecked() { unsaved.incrementAndGet() }

    /**
     * A scan ended and covered [n] new photos. The service calls it after every scan, also with 0: that is the "last check".
     * Without a new cover the file is written at most once a minute, since a scan follows almost every move of the screen.
     */
    @Synchronized
    fun addCovered(c: Context, n: Int) {
        val now = System.currentTimeMillis()
        checkedAt = now
        val sp = prefs(c)
        if (n <= 0 && now - sp.getLong(LAST_CHECK, 0L) in 0 until SAVE_EVERY_MS) return
        val d = numbers(sp).add(unsaved.getAndSet(0), n)
        sp.edit().putLong(DAY, d.day).putInt(CHECKED, d.checked).putInt(COVERED, d.covered).putLong(LAST_CHECK, now).apply()
    }

    /**
     * A cover the user revealed (spec 2.3.4.1: how often covers are opened is the false-cover signal), split by
     * tier. Totals only, on the phone; the opt-in metrics (spec 6.2.8) will report them once they exist.
     */
    fun addReveal(c: Context, sure: Boolean) {
        val k = if (sure) "revealSure" else "reveal"
        val sp = prefs(c)
        sp.edit().putInt(k, sp.getInt(k, 0) + 1).apply()
    }

    /** Today's photos, checked and covered. (A version without [CHECKED] may have covered some earlier today.) */
    fun today(c: Context): DayNumbers = numbers(prefs(c)).add(unsaved.get(), 0).let { it.copy(checked = maxOf(it.checked, it.covered)) }

    /** When the last check was (epoch ms), 0 = never. */
    fun lastCheck(c: Context): Long = checkedAt.takeIf { it > 0L } ?: prefs(c).getLong(LAST_CHECK, 0L)

    /** The filter ran on this phone before: when it is off now, that is not an unfinished setup. */
    fun everActive(c: Context): Boolean = prefs(c).getLong(LAST_ACTIVE, -1) >= 0

    /** The filter ran a scan today. Cheap after the first call of the day. */
    fun markActive(c: Context) {
        val d = today()
        if (markedDay == d) return
        markedDay = d
        val sp = prefs(c)
        val last = sp.getLong(LAST_ACTIVE, -1)
        if (last == d) return
        val streak = if (last == d - 1) sp.getInt(STREAK, 0) + 1 else 1
        sp.edit().putLong(LAST_ACTIVE, d).putInt(STREAK, streak).apply()
    }

    /** Days in a row ending today (or yesterday, before today's first scan). */
    fun streak(c: Context): Int {
        val sp = prefs(c)
        val last = sp.getLong(LAST_ACTIVE, -1)
        return if (last >= today() - 1) sp.getInt(STREAK, 0) else 0
    }
}
