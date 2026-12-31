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

    @Test
    fun aCarouselInChromeTellsOnlyWhereItIs() {
        val t = ScrollTracker()
        fun at(x: Int) = t.sidewaysMove("5/android.view.View/12907", -1, -1, x, 12907)
        assertEquals("nothing to compare with", 0, at(628))
        assertEquals(210, at(838)); assertEquals(-38, at(800))
        assertEquals("another one on the same page", 0, t.sidewaysMove("5/android.view.View/5000", -1, -1, 300, 5000))
        assertEquals("a native row tells how far", 44, t.sidewaysMove("7/RecyclerView/0", 44, 0, 0, 0))
    }

    @Test
    fun appSwitchAndResetMotionClearVelocityAndPathForecastImmediately() {
        val t = ScrollTracker()
        t.onScrollEvent(windowId = 5, className = "androidx.recyclerview.widget.RecyclerView", dx = 0, dy = 300, scrollY = 0, maxScrollY = 0, maxScrollX = 0, now = 1000L, sentAt = 1000L)
        t.onScrollEvent(windowId = 5, className = "androidx.recyclerview.widget.RecyclerView", dx = 0, dy = 300, scrollY = 0, maxScrollY = 0, maxScrollX = 0, now = 1050L, sentAt = 1050L)
        org.junit.Assert.assertTrue(t.velocity > 0f)
        org.junit.Assert.assertTrue(t.path.moving(1080.0))

        // Immediate app switch 30 ms into a fast fling: velocity and path forecast must drop to 0, while cumulative y stays 600f.
        t.onAppChanged()
        assertEquals(0f, t.velocity, 0.001f)
        org.junit.Assert.assertFalse(t.path.moving(1080.0))
        assertEquals(600f, t.y, 0.01f)
        assertEquals(600f, t.path.offset(1080.0, 1080.0), 0.01f)
        assertEquals(0f, t.path.wobble(1080.0, 1080.0), 0.001f)
    }
}
