package app.filterspike

import android.os.SystemClock
import android.view.accessibility.AccessibilityEvent
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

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
        /** The same motion again, but it says where the page is at a moment between two of the other events ([page]): [path] knows more. */
        POSITION,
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

    /** [y] by the distances alone: exact, and one step behind while [page] tells more. */
    private var counted = 0f
    /** The page of a browser that tells its position next to the distances: its scroller, and its position less [counted] ([zero]; NaN = not known, or not to be trusted). */
    private var pageKey: String? = null
    private var zero = Float.NaN
    private var pageAt = 0L
    private var pagePos = 0
    private var countedAt = 0L
    /** Distance told after the page's last word: part of it the page knew already. */
    private var sincePage = 0f
    /** When the motion of now was first heard of. */
    private var setOffAt = 0L
    /** Position and [counted] the last time both stood still, or at the page's first event. */
    private var restPos = 0
    private var restCounted = 0f
    /** The page of the browser that the user left, and where it stood: back there its first event can be measured at once. */
    private var leftKey: String? = null
    private var leftPos = 0f
    private val pageWindows = HashSet<Int>()
    /** A page is scrolling: its events are ahead of the screen, unlike those of other apps. */
    val inPage get() = pageWindows.isNotEmpty()
    /** The page's word is this much older than a distance sent at the same moment, ms (`exp.txt` `weblag`; Redmi 13, 29 Dec 2026: 19-24). */
    var webLagMs = 20L
    /** [ScrollPath.lead] while [inPage] (`exp.txt` `weblead`), and elsewhere (`lead`). */
    var webLead = 0.0
    var lead = 0.0
        set(v) { field = v; path.lead = v }
    /** `exp.txt` `webpos`: 0 = the positions are not used, 1 = all of them, 2 = only until the first distance of a scroll. */
    var positions = 1

    fun onAppChanged() {
        if (!zero.isNaN()) { leftKey = pageKey; leftPos = zero + counted }
        pageKey = null; zero = Float.NaN; pageAt = 0L; countedAt = 0L; sincePage = 0f
        pageWindows.clear(); path.lead = lead
        lockKey = null
        lockHasDelta = false
        deltaWindows.clear()
        lastScrollY.clear()
        lastScrollX.clear()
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
        val isPage = !hasDelta && maxScrollY > 0 && scrollY >= 0 && className.endsWith("WebView")
        if (isPage) { pageWindows += windowId; path.lead = webLead }
        val sent = if (isPage) sentAt - webLagMs else sentAt
        if (sent - max(pageAt, countedAt) > ScrollPath.SURE_MS) { atRest(); setOffAt = sent }
        if (isPage && pageKey == null && key == leftKey) {
            deltaWindows += windowId
            pageKey = key; zero = leftPos - counted; pagePos = leftPos.toInt(); restPos = pagePos; restCounted = counted
        }
        if (isPage) leftKey = null
        if (isPage && windowId in deltaWindows) {
            lastScrollY[key] = scrollY
            return if (page(key, scrollY, now, sent)) Kind.POSITION else Kind.DUPLICATE
        }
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
                if (isPage && pageKey == null) { pageKey = key; restPos = scrollY; restCounted = counted; pagePos = scrollY; pageAt = sent }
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
        addMove(move, now, sent)
        return Kind.VERTICAL
    }

    /**
     * Chrome tells each scroll twice, at different moments: how far (a FrameLayout, about every 115 ms) and where the page is (its WebView, about every 160 ms). On the phone both agree to the pixel
     * at the end of a gesture (29 Dec 2026), so the position is one more sample of the way. True when it was used.
     */
    private fun page(key: String, pos: Int, now: Long, sent: Long): Boolean {
        if (key != pageKey) { pageKey = key; zero = Float.NaN; restPos = pos; restCounted = counted }
        // The first word of a scroll is about its first frame. No finger throws a page faster than TOP_SPEED: another page, or one that grew above.
        val far = FIRST_STEP_PX + TOP_SPEED * (sent - max(pageAt, setOffAt)).coerceAtLeast(0) + if (countedAt >= setOffAt) TOP_SPEED * FIRST_MS else 0f
        val step = abs(pos - pagePos)
        pagePos = pos; pageAt = sent; sincePage = 0f
        if (positions == 0 || zero.isNaN()) return false
        if (step > far) { zero = Float.NaN; return false }
        val offset = pos - zero
        if (sent <= countedAt || offset == y || positions == 2 && countedAt >= setOffAt) return false
        path.moved(offset, offset - y, sent.toDouble())
        y = offset
        return true
    }

    /** Nothing moved for a while: the page's position and the distances mean the same place now, unless much of the way came after the page's last word. */
    private fun atRest() {
        if (pageKey == null || countedAt == 0L || abs(sincePage) > TAIL_PX) return
        val went = counted - restCounted; val told = pagePos - restPos
        zero = if (abs(went) >= SAME_UNIT_PX) { if (abs(told - went) <= UNIT_OFF_PX + abs(went) * UNIT_OFF) pagePos - counted else Float.NaN }
            else if (zero.isNaN()) zero else pagePos - counted
        if (abs(went) >= SAME_UNIT_PX) { restPos = pagePos; restCounted = counted }
    }

    /** Content moved up by [move] px until [sentAt] (from an event, or measured by [ListScrollProbe]). */
    fun addMove(move: Int, now: Long = SystemClock.uptimeMillis(), sentAt: Long = now) {
        val dt = (now - lastMoveAt).coerceIn(MIN_DT_MS, MAX_DT_MS)
        val v = move * 1000f / dt
        velocity = if (now - lastMoveAt > IDLE_MS) v else velocity * (1 - SMOOTH) + v * SMOOTH
        lastAt = now
        lastMoveAt = now
        // The page's last word was about a moment between the last distance and this one, so about a place between them. If not, it does not count the same way.
        if (!zero.isNaN() && pageAt in (countedAt + 1)..sentAt) {
            val told = pagePos - zero
            if (told < min(counted, counted + move) - BETWEEN_PX || told > max(counted, counted + move) + BETWEEN_PX) zero = Float.NaN
        }
        if (sentAt > pageAt) sincePage += move
        counted += move
        val late = !zero.isNaN() && sentAt <= pageAt && pageAt - sentAt < IDLE_MS     // the page has told of a later moment already
        countedAt = sentAt
        if (late) return
        path.moved(counted, counted - y, sentAt.toDouble())
        y = counted
    }

    /** Clears [velocity] when no scroll event arrived for [IDLE_MS]; returns true if it changed. */
    fun settle(): Boolean {
        if (velocity == 0f || SystemClock.uptimeMillis() - lastMoveAt < IDLE_MS) return false
        velocity = 0f
        return true
    }

    companion object {
        const val IDLE_MS = 150L
        /** The first position of a scroll may be this far from the last one, px; the next ones as far as a page goes at [TOP_SPEED], px/ms. A distance that came before tells of [FIRST_MS]. */
        private const val FIRST_STEP_PX = 100f
        private const val TOP_SPEED = 12f
        private const val FIRST_MS = 120
        /** How far outside the two distances around it a position may be, px. */
        private const val BETWEEN_PX = 60f
        /** This much way after the page's last word still lets the two be compared, px. */
        private const val TAIL_PX = 16f
        /** After a way of this length, px, position and distance must have gone equally far, give or take [UNIT_OFF_PX] and [UNIT_OFF] of it (the first event came when it had begun). */
        private const val SAME_UNIT_PX = 200f
        private const val UNIT_OFF_PX = 60f
        private const val UNIT_OFF = 0.05f
        /** An event older than this did not come from a busy moment: its time says nothing. */
        private const val MAX_LATE_MS = 500L
        private const val MIN_DT_MS = 8L
        private const val MAX_DT_MS = 200L
        private const val SMOOTH = 0.5f
    }
}
