package app.filterspike

import android.os.SystemClock
import android.view.accessibility.AccessibilityEvent

/**
 * How far the app's content has scrolled vertically, from TYPE_VIEW_SCROLLED events alone (no tree
 * walk, no IPC). Covers are anchored to the offset at capture time and drawn shifted by how much
 * the content moved since, so they follow photos while the screen scrolls instead of the old
 * full-screen veil (user, 5 Dec 2026). [path] knows the way between two events. Main thread only.
 *
 * Sources, in order: the event's scroll delta (API 28+; RecyclerView and Compose lists report it),
 * else the difference of `scrollY` between two events of the same scroller. Horizontal scrolling
 * (carousels) moves only the covers inside the scroller, by its own way ([SideScroll]). Its distance ([x]) only tells [PhotoMemory] where to look for a photo.
 */
class ScrollTracker {

    enum class Kind {
        /** Vertical movement measured; [y] was updated. */
        VERTICAL,
        /** A sideways scroll (carousel): covers stay where they are, a rescan follows. */
        HORIZONTAL,
        /** The event carries no usable distance: the old path (drop covers, rescan). */
        UNKNOWN,
        /**
         * The first position of a scroller that tells no distance: how far it came is not known, the next event tells. Chrome's page does so at the first scroll after every visit, next to the
         * real distance of another view, and all the covers came down for it (29 Dec 2026).
         */
        FIRST,
        /** Another scroller of the same gesture already drives [y]: counting both doubles it. */
        DUPLICATE,
        /**
         * An old AdapterView list (delta 0,0, item indices only): the caller measures the distance
         * with [ListScrollProbe] off the main thread and reports it through [addMove].
         */
        LIST,
    }

    /** Cumulative vertical content offset in screen px (grows when the user scrolls down), as of the last event. */
    var y = 0f; private set
    /** The same between the events, and a moment ago: what covers and screenshots go by. */
    val path = ScrollPath()
    /** Cumulative sideways offset of whatever scrolled sideways, in screen px (grows when content moves left). A hint only. */
    var x = 0f; private set
    /** Smoothed content speed in px/s, signed like [y]. Zero once events stop for [IDLE_MS]. */
    var velocity = 0f; private set
    /** Last scroll event of any kind (gesture boundary), and last measured movement (speed). */
    private var lastAt = 0L
    private var lastMoveAt = 0L
    /** The same sideways, by window, class and length: Chrome tells only the position of a carousel, and all of them are "View". */
    private val lastScrollX = HashMap<String, Int>()
    /** Last scrollY per scroller (window id + class), for apps that report position but no delta. */
    private val lastScrollY = HashMap<String, Int>()
    /**
     * The scroller that drives [y] in the current gesture. Chrome reports one scroll twice: its
     * FrameLayout with pixel deltas and the WebView with a scrollY in other units; adding both
     * moved covers twice as far as the page (phone, 5 Dec 2026). A scroller with real deltas
     * takes over from a position-only one.
     */
    private var lockKey: String? = null
    private var lockHasDelta = false
    /**
     * Windows in which a vertical scroller has already reported real pixel deltas (`scrollDeltaY`).
     * Chrome's `WebView` often emits a position-only (`scrollY`) event 200-2000+ ms AFTER the
     * `FrameLayout` fling ended (long past [IDLE_MS]); letting it run replayed the entire scroll
     * a second time and jumped covers off the ad (74 times in one 2-min Chrome log, 26 Dec 2026),
     * and also let tiny position-only widgets (`maxScrollY=11`) shift covers.
     */
    private val deltaWindows = HashSet<Int>()

    fun onAppChanged() {
        resetMotion()
        deltaWindows.clear()
        lastScrollY.clear()
        lastScrollX.clear()
    }

    /** Immediate stop on app switch, screen off or configuration change: clears fling velocity and path forecast. */
    fun resetMotion() {
        lockKey = null
        lockHasDelta = false
        velocity = 0f
        lastAt = 0L
        lastMoveAt = 0L
        path.reset(y)
    }

    /** How far the scroller of a [Kind.HORIZONTAL] event went, px; 0 = nowhere, or not known. */
    fun sideways(e: AccessibilityEvent): Int = sidewaysMove("${e.windowId}/${e.className}/${e.maxScrollX}", e.scrollDeltaX, e.scrollDeltaY, e.scrollX, e.maxScrollX)

    internal fun sidewaysMove(scroller: String, dx: Int, dy: Int, scrollX: Int, maxScrollX: Int): Int {
        if (!(dx == -1 && dy == -1)) return dx
        if (maxScrollX <= 0 || scrollX < 0) return 0
        val prev = lastScrollX.put(scroller, scrollX) ?: return 0
        return scrollX - prev
    }

    fun onScroll(e: AccessibilityEvent, now: Long = SystemClock.uptimeMillis()): Kind = onScrollEvent(
        windowId = e.windowId,
        className = e.className?.toString() ?: "",
        dx = e.scrollDeltaX,
        dy = e.scrollDeltaY,
        scrollY = e.scrollY,
        maxScrollY = e.maxScrollY,
        maxScrollX = e.maxScrollX,
        isList = ListScrollProbe.applies(e),
        now = now,
        // When the app sent it; a clock of its own would only be noise.
        sentAt = sentAt(e, now),
    )

    fun sentAt(e: AccessibilityEvent, now: Long = SystemClock.uptimeMillis()): Long = e.eventTime.takeIf { now - it in 0..MAX_LATE_MS } ?: now

    internal fun onScrollEvent(
        windowId: Int,
        className: String,
        dx: Int,
        dy: Int,
        scrollY: Int,
        maxScrollY: Int,
        maxScrollX: Int,
        isList: Boolean = false,
        now: Long = SystemClock.uptimeMillis(),
        sentAt: Long = now,
    ): Kind {
        // AccessibilityRecord marks an unset delta as -1 on both axes.
        val hasDelta = !(dx == -1 && dy == -1)
        val key = "$windowId/$className"
        if (now - lastAt > IDLE_MS) lockKey = null          // a new gesture
        val lock = lockKey
        if (lock != null && lock != key && (lockHasDelta || !hasDelta)) {
            if (maxScrollY > 0 && scrollY >= 0) lastScrollY[key] = scrollY
            return Kind.DUPLICATE
        }
        if (!hasDelta && maxScrollY > 0 && windowId in deltaWindows) {
            if (scrollY >= 0) lastScrollY[key] = scrollY
            return Kind.DUPLICATE
        }
        if (isList) {
            lockKey = key; lockHasDelta = true
            lastAt = now                     // keeps the gesture (and the lock) alive
            return Kind.LIST
        }
        val move: Int? = when {
            hasDelta && dy != 0 -> { deltaWindows += windowId; dy }
            hasDelta && dx != 0 -> { x += dx; return Kind.HORIZONTAL }
            maxScrollY > 0 && scrollY >= 0 -> {
                val prev = lastScrollY.put(key, scrollY)
                if (prev == null) null else scrollY - prev
            }
            maxScrollX > 0 -> return Kind.HORIZONTAL
            hasDelta -> 0          // a scroll event that moved nothing
            else -> null
        }
        if (hasDelta && maxScrollY > 0 && scrollY >= 0) lastScrollY[key] = scrollY
        if (move == null) return if (maxScrollY > 0 && scrollY >= 0) Kind.FIRST else Kind.UNKNOWN
        lockKey = key
        lockHasDelta = hasDelta
        addMove(move, now, sentAt)
        return Kind.VERTICAL
    }

    /** Content moved up by [move] px until [sentAt] (from an event, or measured by [ListScrollProbe]). */
    fun addMove(move: Int, now: Long = SystemClock.uptimeMillis(), sentAt: Long = now) {
        val dt = (now - lastMoveAt).coerceIn(MIN_DT_MS, MAX_DT_MS)
        val v = move * 1000f / dt
        velocity = if (now - lastMoveAt > IDLE_MS) v else velocity * (1 - SMOOTH) + v * SMOOTH
        lastAt = now
        lastMoveAt = now
        y += move
        path.moved(y, move.toFloat(), sentAt.toDouble())
    }

    /** Clears [velocity] when no scroll event arrived for [IDLE_MS]; returns true if it changed. */
    fun settle(): Boolean {
        if (velocity == 0f || SystemClock.uptimeMillis() - lastMoveAt < IDLE_MS) return false
        velocity = 0f
        return true
    }

    companion object {
        const val IDLE_MS = 150L
        /** An event older than this did not come from a busy moment: its time says nothing. */
        private const val MAX_LATE_MS = 500L
        private const val MIN_DT_MS = 8L
        private const val MAX_DT_MS = 200L
        private const val SMOOTH = 0.5f
    }
}
