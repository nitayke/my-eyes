package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * Unit tests for [ScrollTracker], focused on Chrome's dual-scroller (FrameLayout pixel deltas +
 * delayed WebView scrollY) that caused covers to jump after scrolling stopped (26 Dec 2026).
 */
class ScrollTrackerTest {

    @Test
    fun chromeDelayedWebViewAfterIdleIsDuplicate() {
        val t = ScrollTracker()
        // Initial WebView event before any FrameLayout delta: establishes baseline scrollY.
        assertEquals(
            ScrollTracker.Kind.FIRST,
            t.onScrollEvent(windowId = 5, className = "android.webkit.WebView", dx = -1, dy = -1, scrollY = 1338, maxScrollY = 6788, maxScrollX = 0, now = 1000L),
        )
        // FrameLayout scrolls +133 px with real pixel deltas.
        assertEquals(
            ScrollTracker.Kind.VERTICAL,
            t.onScrollEvent(windowId = 5, className = "android.widget.FrameLayout", dx = 0, dy = 133, scrollY = 0, maxScrollY = 0, maxScrollX = 0, now = 2000L),
        )
        assertEquals(133f, t.y, 0.01f)

        // WebView arrives 305 ms later (past IDLE_MS = 150 ms) reporting the same +133 px in scrollY.
        assertEquals(
            ScrollTracker.Kind.DUPLICATE,
            t.onScrollEvent(windowId = 5, className = "android.webkit.WebView", dx = -1, dy = -1, scrollY = 1471, maxScrollY = 6921, maxScrollX = 0, now = 2305L),
        )
        assertEquals(133f, t.y, 0.01f)

        // Even 14 seconds later, a lazy-load WebView scrollY event must not move y.
        assertEquals(
            ScrollTracker.Kind.DUPLICATE,
            t.onScrollEvent(windowId = 5, className = "android.webkit.WebView", dx = -1, dy = -1, scrollY = 1600, maxScrollY = 8385, maxScrollX = 0, now = 16500L),
        )
        assertEquals(133f, t.y, 0.01f)
    }

    @Test
    fun tinyPositionOnlyWidgetInDeltaWindowIsIgnored() {
        val t = ScrollTracker()
        t.onScrollEvent(windowId = 5, className = "android.widget.FrameLayout", dx = 0, dy = 50, scrollY = 0, maxScrollY = 0, maxScrollX = 0, now = 1000L)
        assertEquals(50f, t.y, 0.01f)
        // Inner animated android.view.View oscillating 0..10 in the same Chrome window.
        assertEquals(
            ScrollTracker.Kind.DUPLICATE,
            t.onScrollEvent(windowId = 5, className = "android.view.View", dx = -1, dy = -1, scrollY = 10, maxScrollY = 11, maxScrollX = 0, now = 2000L),
        )
        assertEquals(50f, t.y, 0.01f)
    }

    @Test
    fun positionOnlyAppStillTracksVerticalScroll() {
        val t = ScrollTracker()
        assertEquals(
            ScrollTracker.Kind.FIRST,
            t.onScrollEvent(windowId = 9, className = "android.widget.ScrollView", dx = -1, dy = -1, scrollY = 100, maxScrollY = 3000, maxScrollX = 0, now = 1000L),
        )
        assertEquals(
            ScrollTracker.Kind.VERTICAL,
            t.onScrollEvent(windowId = 9, className = "android.widget.ScrollView", dx = -1, dy = -1, scrollY = 240, maxScrollY = 3000, maxScrollX = 0, now = 1200L),
        )
        assertEquals(140f, t.y, 0.01f)
    }

    @Test
    fun horizontalDeltaCarouselDoesNotSuppressPositionOnlyVerticalScroll() {
        val t = ScrollTracker()
        // Horizontal carousel reports dx != 0, dy == 0.
        assertEquals(
            ScrollTracker.Kind.HORIZONTAL,
            t.onScrollEvent(windowId = 9, className = "androidx.recyclerview.widget.RecyclerView", dx = 80, dy = 0, scrollY = 0, maxScrollY = 0, maxScrollX = 0, now = 1000L),
        )
        // Vertical position-only ScrollView in the same window must still work.
        t.onScrollEvent(windowId = 9, className = "android.widget.ScrollView", dx = -1, dy = -1, scrollY = 100, maxScrollY = 3000, maxScrollX = 0, now = 1500L)
        assertEquals(
            ScrollTracker.Kind.VERTICAL,
            t.onScrollEvent(windowId = 9, className = "android.widget.ScrollView", dx = -1, dy = -1, scrollY = 220, maxScrollY = 3000, maxScrollX = 0, now = 1700L),
        )
        assertEquals(120f, t.y, 0.01f)
    }

    @Test
    fun onAppChangedClearsDeltaWindowMemory() {
        val t = ScrollTracker()
        t.onScrollEvent(windowId = 5, className = "android.widget.FrameLayout", dx = 0, dy = 80, scrollY = 0, maxScrollY = 0, maxScrollX = 0, now = 1000L)
        t.onAppChanged()
        // New app reuses windowId 5 with only a position-based ScrollView.
        t.onScrollEvent(windowId = 5, className = "android.widget.ScrollView", dx = -1, dy = -1, scrollY = 200, maxScrollY = 3000, maxScrollX = 0, now = 2000L)
        assertEquals(
            ScrollTracker.Kind.VERTICAL,
            t.onScrollEvent(windowId = 5, className = "android.widget.ScrollView", dx = -1, dy = -1, scrollY = 350, maxScrollY = 3000, maxScrollX = 0, now = 2300L),
        )
        assertEquals(230f, t.y, 0.01f)
    }

    @Test
    fun theWayBetweenTheEventsStartsWhereTheyWereSent() {
        val t = ScrollTracker()
        fun list(dy: Int, sent: Long, came: Long) = t.onScrollEvent(windowId = 5, className = "androidx.recyclerview.widget.RecyclerView", dx = 0, dy = dy, scrollY = 0,
            maxScrollY = 0, maxScrollX = 0, now = came, sentAt = sent)
        list(200, 1000L, 1006L); list(200, 1113L, 1150L)
        assertEquals(400f, t.y, 0.01f)
        assertEquals("a late event tells where the content was when it was sent", 400f, t.path.offset(1113.0, 1150.0), 0.5f)
        assertEquals("content goes on", 485f, t.path.offset(1163.0), 25f)
        assertEquals("and stands when nothing more comes", 400f, t.path.offset(1113.0 + ScrollPath.SURE_MS), 0f)
    }

    @Test
    fun anEventThatTellsNothingIsStillUnknown() {
        val t = ScrollTracker()
        assertEquals(ScrollTracker.Kind.UNKNOWN, t.onScrollEvent(windowId = 9, className = "a.B", dx = -1, dy = -1, scrollY = -1, maxScrollY = -1, maxScrollX = -1, now = 1000L))
    }

    // ---- Chrome: the page's position next to the distances (phone logs of 29 Dec 2026)

    private fun ScrollTracker.web(pos: Int, at: Long, max: Int = 90000) = onScrollEvent(windowId = 5, className = "android.webkit.WebView", dx = -1, dy = -1, scrollY = pos, maxScrollY = max, maxScrollX = 0, now = at)
    private fun ScrollTracker.frame(dy: Int, at: Long) = onScrollEvent(windowId = 5, className = "android.widget.FrameLayout", dx = 0, dy = dy, scrollY = 0, maxScrollY = 0, maxScrollX = 0, now = at)
    /** One whole gesture of 600 px, page from 500 to 1100: from the next one on it is known that both count the same px. */
    private fun chrome() = ScrollTracker().apply { web(500, 1000); frame(300, 1100); web(900, 1170); frame(300, 1215); web(1100, 1250) }

    @Test
    fun thePageTellsOfTheNextScrollBeforeTheDistanceDoes() {
        val t = chrome()
        assertEquals(600f, t.y, 0.01f)
        assertEquals(ScrollTracker.Kind.POSITION, t.web(1180, 3000))
        assertEquals(680f, t.y, 0.01f)
        assertEquals("the same way, not one more", ScrollTracker.Kind.VERTICAL, t.frame(150, 3095))
        assertEquals(750f, t.y, 0.01f)
    }

    /** Redmi 13, 29 Dec 2026: the second position came before the first distance, and was thrown away as too far. */
    @Test
    fun aPageThatSetsOffFastIsFollowed() {
        val t = chrome()
        assertEquals(ScrollTracker.Kind.POSITION, t.web(1102, 3000))
        assertEquals(ScrollTracker.Kind.POSITION, t.web(1500, 3100))
        assertEquals(1000f, t.y, 0.01f)
        t.frame(402, 3102)
        assertEquals(1002f, t.y, 0.01f)
        assertEquals(ScrollTracker.Kind.POSITION, t.web(1900, 3200))
    }

    @Test
    fun aGestureThatEndsWithASmallDistanceStillTellsWhereThePageIs() {
        val t = ScrollTracker()
        t.web(500, 1000); t.frame(300, 1100); t.web(1096, 1170); t.frame(296, 1215); t.web(1096, 1230); t.frame(4, 1330)
        assertEquals(ScrollTracker.Kind.POSITION, t.web(1130, 3000))
        assertEquals(630f, t.y, 5f)
    }

    @Test
    fun aPageThatDisagreesWithTheDistancesIsNoLongerUsed() {
        val t = chrome()
        t.web(1102, 3000); t.web(1700, 3100)
        t.frame(80, 3110)
        assertEquals("the distances are right", 680f, t.y, 0.01f)
        assertEquals(ScrollTracker.Kind.DUPLICATE, t.web(1900, 3200))
        assertEquals(680f, t.y, 0.01f)
    }

    @Test
    fun aPagePositionInOtherUnitsIsNotUsed() {
        val t = ScrollTracker()
        t.web(500, 1000); t.frame(300, 1100); t.web(600, 1170); t.frame(300, 1215); t.web(700, 1250)     // zoomed: 600 px on the screen, 200 on the page
        assertEquals(ScrollTracker.Kind.DUPLICATE, t.web(730, 3000))
        assertEquals(600f, t.y, 0.01f)
    }

    @Test
    fun anotherPageInTheSameTabIsNotAScroll() {
        val t = chrome()
        assertEquals(ScrollTracker.Kind.DUPLICATE, t.web(0, 5000, max = 4000))
        assertEquals(600f, t.y, 0.01f)
    }

    @Test
    fun backInChromeTheFirstScrollIsMeasured() {
        val t = chrome()
        t.web(1100, 1500); t.onAppChanged()
        assertEquals(ScrollTracker.Kind.POSITION, t.web(1150, 9000))
        assertEquals(650f, t.y, 0.01f)
        t.frame(120, 9095)
        assertEquals(720f, t.y, 0.01f)
    }

    @Test
    fun aCarouselInChromeTellsOnlyWhereItIs() {
        val t = ScrollTracker()
        fun at(x: Int) = t.sidewaysMove("5/android.view.View/12907", -1, -1, x, 12907)
        assertEquals("nothing to compare with", 0, at(628))
        assertEquals(210, at(838)); assertEquals(-38, at(800))
        assertEquals("another one on the same page", 0, t.sidewaysMove("5/android.view.View/5000", -1, -1, 300, 5000))
        assertEquals("a native row tells how far", 44, t.sidewaysMove("7/RecyclerView/0", 44, 0, 0, 0))
    }
}
