package app.filterspike

import android.graphics.Rect
import android.view.accessibility.AccessibilityEvent

/**
 * Scroll distance for old AdapterView lists (ListView, GridView), whose scroll events carry a
 * delta of 0,0 and no scrollY: only the first visible item index. WhatsApp's chat is one
 * (phone, 5 Dec 2026). Measures the screen top of the first few visible items through the
 * accessibility tree and compares an item seen in both this and the previous event.
 *
 * Tree reads are IPC: call [measure] on the tree worker only, never on the scan path.
 */
class ListScrollProbe {

    private var key = ""
    private var from = -1
    private var tops = IntArray(0)
    private var bottoms = IntArray(0)
    private val r = Rect()
    private val list = Rect()
    /** Rows of the screen the list takes at the last [measure], and when it was asked (uptimeMillis). */
    var top = 0; private set
    var bottom = 0; private set
    var boundsAt = 0L; private set
    /** When the item behind the last answer was measured (uptimeMillis): the list goes on moving while we ask. */
    var measuredAt = 0L; private set

    /** Pixels the content moved up since the previous event of the same list; null if unknown. */
    fun measure(e: AccessibilityEvent): Int? {
        val src = e.source ?: return null
        src.getBoundsInScreen(list)
        top = list.top; bottom = list.bottom; boundsAt = android.os.SystemClock.uptimeMillis()
        val k = "${e.windowId}/${e.className}"
        val n = minOf(src.childCount, PROBE_ITEMS)
        val t = IntArray(n) { UNKNOWN }
        val b = IntArray(n) { UNKNOWN }
        val at = LongArray(n)
        for (i in 0 until n) src.getChild(i)?.let { c ->
            c.getBoundsInScreen(r)
            at[i] = android.os.SystemClock.uptimeMillis()
            // Bounds are clipped to the list: an edge on the list's own edge is not the item's.
            if (r.top > list.top) t[i] = r.top
            if (r.bottom < list.bottom) b[i] = r.bottom
        }
        var dy: Int? = null
        if (k == key && from >= 0) {
            for (i in 0 until n) {
                val j = e.fromIndex + i - from          // the same item in the previous probe
                if (j !in tops.indices) continue
                if (t[i] != UNKNOWN && tops[j] != UNKNOWN) { dy = tops[j] - t[i]; measuredAt = at[i]; break }
                if (b[i] != UNKNOWN && bottoms[j] != UNKNOWN) { dy = bottoms[j] - b[i]; measuredAt = at[i]; break }
            }
        }
        key = k; from = e.fromIndex; tops = t; bottoms = b
        return dy
    }

    companion object {
        private const val PROBE_ITEMS = 3
        private const val UNKNOWN = Int.MIN_VALUE

        /**
         * An old AdapterView scroll event (ListView / GridView): no pixel distance, only item indices.
         * Never match RecyclerView (which emits transient 0,0 events alongside real scrollDeltaY;
         * probing it double-counted scrolls by ~2x on YouTube/Facebook, phone, 5 Dec 2026).
         */
        fun applies(e: AccessibilityEvent): Boolean =
            appliesClass(e.className?.toString(), e.scrollDeltaX, e.scrollDeltaY, e.maxScrollY, e.itemCount, e.fromIndex)

        internal fun appliesClass(
            className: String?, dx: Int, dy: Int, maxScrollY: Int, itemCount: Int, fromIndex: Int,
        ): Boolean {
            if (className == null) return false
            if (!className.contains("ListView") && !className.contains("GridView")) return false
            return dx == 0 && dy == 0 && maxScrollY <= 0 && itemCount > 0 && fromIndex >= 0
        }
    }
}
