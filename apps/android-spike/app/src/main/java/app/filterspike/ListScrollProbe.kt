package app.filterspike

import android.graphics.Rect
import android.util.Log
import android.view.accessibility.AccessibilityEvent
import kotlin.math.abs

/**
 * Scroll distance for old AdapterView lists (ListView, GridView), whose scroll events carry no
 * reliable pixel delta (0,0 or small edge-bounce values) and no scrollY: only the first visible
 * item index. WhatsApp's chat is one (phone, 5 Dec 2026). Measures the screen bounds of the first
 * few visible items through the accessibility tree and compares items seen in both this and the
 * previous event.
 *
 * Matching uses each child node's stable accessibility identity (`AccessibilityNodeInfo.hashCode()`,
 * backed by `View.mAccessibilityViewId` + `windowId`) grouped by index shift so stale `e.fromIndex`,
 * full-width clipped photo rows, and recycled views cannot produce wrong-direction jumps (WhatsApp
 * phone logs, 27 Dec 2026).
 *
 * Tree reads are IPC: call [measure] on the tree worker only, never on the scan path.
 */
class ListScrollProbe {

    internal data class Item(
        val left: Int,
        val right: Int,
        val top: Int,
        val bottom: Int,
        val at: Long,
        val row: Int = -1,
        val id: Int = 0,
    )

    private var key = ""
    private var from = -1
    private var prev = emptyList<Item>()
    private val r = Rect()
    private val list = Rect()
    @Volatile private var resetPending = false

    /** Rows of the screen the list takes at the last [measure], and when it was asked (uptimeMillis). */
    var top = 0; private set
    var bottom = 0; private set
    var boundsAt = 0L; private set
    /** When the item behind the last answer was measured (uptimeMillis): the list goes on moving while we ask. */
    var measuredAt = 0L; private set

    /** Discards saved item positions on the next [measure] (safe to call from the main thread). */
    fun reset() {
        resetPending = true
    }

    private fun clear() {
        key = ""
        from = -1
        prev = emptyList()
    }

    /** Pixels the content moved up since the previous event of the same list; null if unknown. */
    fun measure(e: AccessibilityEvent): Int? {
        if (resetPending) {
            resetPending = false
            clear()
        }
        val src = e.source ?: return null
        src.getBoundsInScreen(list)
        top = list.top; bottom = list.bottom; boundsAt = android.os.SystemClock.uptimeMillis()
        val k = "${e.windowId}/${e.className}"
        val n = minOf(src.childCount, PROBE_ITEMS)
        val items = ArrayList<Item>(n)
        for (i in 0 until n) {
            val c = src.getChild(i) ?: continue
            c.getBoundsInScreen(r)
            val at = android.os.SystemClock.uptimeMillis()
            // Bounds are clipped to the list: an edge on the list's own edge is not the item's.
            val t = if (r.top > list.top) r.top else UNKNOWN
            val b = if (r.bottom < list.bottom) r.bottom else UNKNOWN
            val row = c.collectionItemInfo?.rowIndex ?: -1
            items += Item(r.left, r.right, t, b, at, row, c.hashCode())
        }
        val dy = measureItems(k, e.fromIndex, items)
        Log.d(TAG, "list probe: from=${e.fromIndex} n=${items.size} dy=$dy")
        return dy
    }

    /** Pure matching logic, unit-tested on the JVM without Android mocks. */
    internal fun measureItems(k: String, fromIndex: Int, items: List<Item>): Int? {
        if (resetPending) {
            resetPending = false
            clear()
        }
        if (k != key || from < 0 || prev.isEmpty() || items.isEmpty()) {
            key = k; from = fromIndex; prev = items
            return null
        }

        val hasIds = prev.any { it.id != 0 } && items.any { it.id != 0 }
        val match = matchByRow(prev, items)
            ?: if (hasIds) matchById(prev, items) else matchByIndex(prev, items, fromIndex - from)
        key = k
        from = if (match != null) fromIndex + match.err else fromIndex
        prev = items
        if (match == null) return null
        measuredAt = match.at
        return match.dy
    }

    private class Match(val dy: Int, val at: Long, val score: Int, val err: Int, val count: Int = 1)

    /** When AccessibilityNodeInfo provides live row indices, pair by row directly (never stale). */
    private fun matchByRow(prev: List<Item>, curr: List<Item>): Match? {
        val prevByRow = HashMap<Int, Item>()
        for (p in prev) if (p.row >= 0) prevByRow[p.row] = p
        if (prevByRow.isEmpty()) return null
        val pairs = ArrayList<Pair<Item, Item>>()
        for (c in curr) {
            if (c.row < 0) continue
            prevByRow[c.row]?.let { pairs += it to c }
        }
        if (pairs.isEmpty()) return null
        return verifyPairs(pairs, err = 0)
    }

    /**
     * Pairs visible children by their live view identity (`Item.id`), grouped by index shift
     * `prevIndex - currIndex`. All non-recycled children share the exact same shift, so a view
     * recycled from one end of the list to the other cannot corrupt or veto the real scroll.
     */
    private fun matchById(prev: List<Item>, curr: List<Item>): Match? {
        val prevIdx = HashMap<Int, Int>(prev.size * 2)
        for (j in prev.indices) {
            val id = prev[j].id
            if (id != 0) prevIdx[id] = j
        }
        val byShift = HashMap<Int, ArrayList<Pair<Item, Item>>>()
        for (i in curr.indices) {
            val id = curr[i].id
            if (id == 0) continue
            val j = prevIdx[id] ?: continue
            val shift = j - i
            byShift.getOrPut(shift) { ArrayList() }.add(prev[j] to curr[i])
        }
        var best: Match? = null
        for ((_, pairs) in byShift) {
            val m = verifyPairs(pairs, err = 0) ?: continue
            if (best == null ||
                m.count > best.count ||
                (m.count == best.count && abs(m.dy) < abs(best.dy)) ||
                (m.count == best.count && abs(m.dy) == abs(best.dy) && m.score > best.score)
            ) {
                best = m
            }
        }
        return best
    }

    /**
     * Fallback when node IDs are unavailable (unit tests): pairs [curr] against [prev] using the
     * event's index delta, tolerating small shifts (±1, ±2).
     */
    private fun matchByIndex(prev: List<Item>, curr: List<Item>, expected: Int): Match? {
        var best: Match? = null
        for (err in SHIFT_ERRORS) {
            val shift = expected + err
            val pairs = ArrayList<Pair<Item, Item>>()
            for (i in curr.indices) {
                val j = i + shift
                if (j in prev.indices) pairs += prev[j] to curr[i]
            }
            if (pairs.isEmpty()) continue
            val m = verifyPairs(pairs, err) ?: continue
            if (err != 0 && m.score < 2) continue
            if (err == 0 && m.score >= 2) return m
            if (best == null || m.score > best.score) best = m
        }
        return best
    }

    /** Checks that all paired items share geometry and moved by the same vertical distance. */
    private fun verifyPairs(pairs: List<Pair<Item, Item>>, err: Int): Match? {
        var minDy = Int.MAX_VALUE
        var maxDy = Int.MIN_VALUE
        var score = 0
        var count = 0
        var chosenDy = 0
        var chosenAt = 0L
        var bestWeight = 0

        for ((p, c) in pairs) {
            if (abs(p.left - c.left) > EDGE_TOL || abs(p.right - c.right) > EDGE_TOL) return null
            val dyTop = if (p.top != UNKNOWN && c.top != UNKNOWN) p.top - c.top else null
            val dyBot = if (p.bottom != UNKNOWN && c.bottom != UNKNOWN) p.bottom - c.bottom else null
            if (dyTop != null && dyBot != null && abs(dyTop - dyBot) > HEIGHT_TOL) return null

            val dy = dyTop ?: dyBot ?: continue
            val weight = if (dyTop != null && dyBot != null) 2 else 1
            if (dy < minDy) minDy = dy
            if (dy > maxDy) maxDy = dy
            score += weight
            count++
            if (weight > bestWeight) {
                bestWeight = weight
                chosenDy = dy
                chosenAt = c.at
            }
        }
        if (score == 0 || maxDy - minDy > MAX_SPREAD_PX) return null
        return Match(chosenDy, chosenAt, score, err, count)
    }

    companion object {
        private const val TAG = "FilterSpike"
        private const val PROBE_ITEMS = 5
        internal const val UNKNOWN = Int.MIN_VALUE
        private const val EDGE_TOL = 2
        private const val HEIGHT_TOL = 6
        /** Two children read a few ms apart during a fast fling can differ slightly in y. */
        private const val MAX_SPREAD_PX = 24
        private val SHIFT_ERRORS = intArrayOf(0, 1, -1, 2, -2)

        /**
         * An old AdapterView scroll event (ListView / GridView): no reliable pixel distance, only
         * item indices. ListView also emits small non-zero `scrollDeltaY` values (±5..±17 px) on
         * overscroll/edge bounce while the actual list scrolls hundreds of pixels (WhatsApp phone
         * logs, 27 Dec 2026), so do not require `dy == 0`. Never match RecyclerView (which emits
         * transient 0,0 events alongside real scrollDeltaY; probing it double-counted scrolls by
         * ~2x on YouTube/Facebook, phone, 5 Dec 2026).
         */
        fun applies(e: AccessibilityEvent): Boolean =
            appliesClass(e.className?.toString(), e.scrollDeltaX, e.scrollDeltaY, e.maxScrollY, e.itemCount, e.fromIndex)

        internal fun appliesClass(
            className: String?, dx: Int, dy: Int, maxScrollY: Int, itemCount: Int, fromIndex: Int,
        ): Boolean {
            if (className == null) return false
            if (!className.contains("ListView") && !className.contains("GridView")) return false
            return (dx == 0 || dx == -1) && maxScrollY <= 0 && itemCount > 0 && fromIndex >= 0
        }
    }
}
