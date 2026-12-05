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

    /** Pixels the content moved up since the previous event of the same list; null if unknown. */
    fun measure(e: AccessibilityEvent): Int? {
        val src = e.source ?: return null
        src.getBoundsInScreen(list)
        val k = "${e.windowId}/${e.className}"
        val n = minOf(src.childCount, PROBE_ITEMS)
        val t = IntArray(n) { UNKNOWN }
        val b = IntArray(n) { UNKNOWN }
        for (i in 0 until n) src.getChild(i)?.let { c ->
            c.getBoundsInScreen(r)
            // Bounds are clipped to the list: an edge on the list's own edge is not the item's.
            if (r.top > list.top) t[i] = r.top
            if (r.bottom < list.bottom) b[i] = r.bottom
        }
        var dy: Int? = null
        if (k == key && from >= 0) {
            for (i in 0 until n) {
                val j = e.fromIndex + i - from          // the same item in the previous probe
                if (j !in tops.indices) continue
                if (t[i] != UNKNOWN && tops[j] != UNKNOWN) { dy = tops[j] - t[i]; break }
                if (b[i] != UNKNOWN && bottoms[j] != UNKNOWN) { dy = bottoms[j] - b[i]; break }
            }
        }
        key = k; from = e.fromIndex; tops = t; bottoms = b
        return dy
    }

    companion object {
        private const val PROBE_ITEMS = 3
        private const val UNKNOWN = Int.MIN_VALUE

        /** An AdapterView scroll event: no pixel distance, but item indices. */
        fun applies(e: AccessibilityEvent): Boolean =
            e.scrollDeltaX == 0 && e.scrollDeltaY == 0 && e.maxScrollY <= 0 && e.itemCount > 0 && e.fromIndex >= 0
    }
}
