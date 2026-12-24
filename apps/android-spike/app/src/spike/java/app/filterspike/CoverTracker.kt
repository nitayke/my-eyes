package app.filterspike

/**
 * Follows each cover from the scan that raised it to the one that dropped it ([CoverLog] writes the result). Pure, so it runs in JVM
 * tests; main thread only. Rects are IntArray(left, top, right, bottom) in page coordinates (screen + scroll offset).
 */
class CoverTracker(private val newId: () -> String) {

    enum class State { WAITING, SHOWN, CLEARED, CLOSED }

    /** How a cover ended. */
    object End {
        /** A scan of the same screen no longer covers it: the model changed its mind. */
        const val SCAN = "scan"
        /** The second look did not confirm it; it was never shown. */
        const val DENIED = "denied"
        /** Dropped by a motion, and the next scan of the same kind of screen left the place uncovered. */
        const val MOTION = "motion"
        /** Dropped by a motion that opened another kind of screen. */
        const val WINDOW = "window"
        const val SCROLLED = "scrolled"
        /** The user left, or no scan followed: nothing to compare with. */
        const val LEFT = "left"
    }

    class Item(val id: String, val pkg: String, val cls: String, var page: IntArray, var state: State, val firstAt: Long) {
        val waited = state == State.WAITING
        /** When it was last raised; 0 = never shown. */
        var shownAt = if (state == State.SHOWN) firstAt else 0L
        /** Time on screen, without the gaps. */
        var shownMs = 0L
        var clearedAt = 0L
        /** Times a motion took it down and the next scan raised it again, and how long it was down. */
        var blinks = 0
        var gapMs = 0L
        var endedAt = 0L
        var end: String? = null

        /** "yes": up for under [FLASH_MS] and dropped by a scan of the same screen; "maybe": the same, but the screen moved in between. */
        val flash: String get() = when {
            end == null || shownAt == 0L || shownMs >= FLASH_MS -> "no"
            end == End.SCAN -> "yes"
            end == End.MOTION || end == End.WINDOW -> "maybe"
            else -> "no"
        }
    }

    val open = ArrayList<Item>()

    /** A scan was applied: [shown] and [waiting] are its covers, [view] the visible content. Returns the items that opened, changed or closed. */
    fun applied(pkg: String, cls: String, now: Long, shown: List<IntArray>, waiting: List<IntArray>, view: IntArray): List<Item> {
        val touched = ArrayList<Item>()
        val leftShown = shown.toMutableList()
        val leftWaiting = waiting.toMutableList()
        for (e in open.toList()) {
            val gone = e.pkg != pkg || (e.state == State.CLEARED && now - e.clearedAt > AFTER_MS)
            if (gone) { touched += close(e, End.LEFT, now); continue }
            val newScreen = e.state == State.CLEARED && e.cls != cls
            if (newScreen) {
                val again = (shown + waiting).any { CoverHold.samePhoto(it, e.page) }
                touched += close(e, if (again) End.LEFT else End.WINDOW, now)
                continue
            }
            val s = leftShown.firstOrNull { CoverHold.samePhoto(it, e.page) }
            val w = if (s == null) leftWaiting.firstOrNull { CoverHold.samePhoto(it, e.page) } else null
            if (s != null) {
                leftShown.remove(s)
                e.page = s
                if (e.state != State.SHOWN) { raise(e, now); touched += e }
            } else if (w != null) {
                leftWaiting.remove(w)
                e.page = w
            } else {
                touched += close(e, when {
                    !mostlyIn(e.page, view) -> End.SCROLLED
                    e.state == State.WAITING -> End.DENIED
                    e.state == State.CLEARED -> if (e.shownAt == 0L) End.LEFT else End.MOTION
                    else -> End.SCAN
                }, now)
            }
        }
        for (r in leftShown) touched += Item(newId(), pkg, cls, r, State.SHOWN, now).also { open += it }
        for (r in leftWaiting) touched += Item(newId(), pkg, cls, r, State.WAITING, now).also { open += it }
        return touched
    }

    /** Covers that waited for a second look are shown without one. */
    fun released(now: Long): List<Item> = open.filter { it.state == State.WAITING }.onEach { raise(it, now) }

    /** All covers were taken down at once (window change, untracked motion); the next scan says what that was. */
    fun cleared(now: Long): List<Item> {
        val hit = open.filter { it.state == State.SHOWN || it.state == State.WAITING }
        for (e in hit) {
            if (e.state == State.SHOWN) e.shownMs += now - e.shownAt
            e.state = State.CLEARED
            e.clearedAt = now
        }
        return hit
    }

    private fun raise(e: Item, now: Long) {
        if (e.state == State.CLEARED && e.shownAt > 0) { e.blinks++; e.gapMs += now - e.clearedAt }
        e.state = State.SHOWN
        e.shownAt = now
    }

    private fun close(e: Item, end: String, now: Long): Item {
        if (e.state == State.SHOWN) e.shownMs += now - e.shownAt
        e.endedAt = if (e.state == State.CLEARED) e.clearedAt else now
        e.state = State.CLOSED
        e.end = end
        open.remove(e)
        return e
    }

    companion object {
        /** A cover up for less than this is a flash. */
        const val FLASH_MS = 2000L
        /** A scan this long after the covers were taken down says nothing about them any more. */
        const val AFTER_MS = 2000L

        fun mostlyIn(r: IntArray, view: IntArray): Boolean {
            val w = minOf(r[2], view[2]) - maxOf(r[0], view[0])
            val h = minOf(r[3], view[3]) - maxOf(r[1], view[1])
            return w > 0 && h > 0 && 2L * w * h >= (r[2] - r[0]).toLong() * (r[3] - r[1])
        }
    }
}
