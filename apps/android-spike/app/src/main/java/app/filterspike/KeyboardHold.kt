package app.filterspike

/**
 * Do the covers stay when a window tells that it changed (31 Dec 2026)? Chrome sends a window event when the keyboard opens or closes, and every window event took the covers away until the next
 * scan: the photos were in sight for 0.4-0.7 s each time (Redmi 13). The event of an opening comes 10-380 ms before the system lists the keyboard, so it can't be told from a new page at once:
 * the covers of the same window wait a moment. If a keyboard shows, they stay until a scan replaces them; if not, they go, and come back should the keyboard show after all.
 *
 * Pure (no android.*) so it runs in JVM unit tests. Main thread. Times in ms.
 */
class KeyboardHold {
    enum class Act { NOTHING, CLEAR, RESTORE }

    private var since = -1L
    private var keyboard = false
    private var cleared = false

    /** A window event. [same]: from the window that the covers were found in. [up]: a keyboard is there. True: the covers stay for now, and [late] is due after [wait]. */
    fun window(now: Long, same: Boolean, up: Boolean): Boolean {
        if (!same) { done(); return false }
        if (since < 0) { since = now; cleared = false; keyboard = false }   // a row of events does not make it longer
        if (up) keyboard = true
        if (now - since >= MAX_MS) { done(); return false }
        return !cleared
    }

    /** ms from [now] until the covers have to go unless a scan came. */
    fun wait(now: Long): Long = maxOf(0L, since + (if (keyboard) MAX_MS else QUIET_MS) - now)

    /** The keyboard opened, moved or closed. */
    fun keyboard(now: Long): Act {
        if (since < 0 || now - since >= MAX_MS) return Act.NOTHING
        keyboard = true
        if (!cleared) return Act.NOTHING
        cleared = false
        return Act.RESTORE
    }

    /** The wait is over. */
    fun late(now: Long): Act {
        if (since < 0 || cleared || wait(now) > 0) return Act.NOTHING
        if (keyboard) done() else cleared = true
        return Act.CLEAR
    }

    /** A scan had its say, or something else took the covers away. */
    fun done() { since = -1; keyboard = false; cleared = false }

    val waiting get() = since >= 0 && !cleared

    companion object {
        /** So long the covers may stand over what may be another page of the same window. */
        const val QUIET_MS = 150L
        /** Room for one refused screenshot and a scan; the covers never stay longer without one. */
        const val MAX_MS = 900L
    }
}
