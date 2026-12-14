package app.filterspike

import android.content.Context
import android.content.SharedPreferences
import java.time.LocalDate

/**
 * Two numbers for the home screen, kept on the phone only (never uploaded, never logged per app):
 * photos covered today, and days in a row the filter ran. "Covered" counts a photo when it is
 * classified fresh and covered, so the same photo seen again from the cache is not counted twice;
 * scrolling far back may count it again. Written by the service, read by the home screen
 * (same process: the home screen listens for changes and rolls the number up live).
 */
object Stats {
    const val FILE = "stats"
    private const val DAY = "day"            // epoch day of [COVERED]
    private const val COVERED = "covered"
    private const val LAST_ACTIVE = "lastActive"
    private const val STREAK = "streak"

    @Volatile private var markedDay = -1L

    fun prefs(c: Context): SharedPreferences = c.getSharedPreferences(FILE, Context.MODE_PRIVATE)

    private fun today() = LocalDate.now().toEpochDay()

    fun addCovered(c: Context, n: Int) {
        if (n <= 0) return
        val sp = prefs(c)
        val d = today()
        val base = if (sp.getLong(DAY, -1) == d) sp.getInt(COVERED, 0) else 0
        sp.edit().putLong(DAY, d).putInt(COVERED, base + n).apply()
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

    fun coveredToday(c: Context): Int {
        val sp = prefs(c)
        return if (sp.getLong(DAY, -1) == today()) sp.getInt(COVERED, 0) else 0
    }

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
