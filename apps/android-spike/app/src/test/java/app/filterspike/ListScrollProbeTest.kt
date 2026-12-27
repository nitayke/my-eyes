package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Unit tests for [ListScrollProbe], covering WhatsApp ListView quirks observed in phone logs
 * (27 Dec 2026): small non-zero bounce deltas bypassing the probe, stale `fromIndex` vs live
 * child bounds causing wrong-direction jumps, and chat switches keeping the same windowId.
 */
class ListScrollProbeTest {

    private fun item(left: Int, right: Int, top: Int, bottom: Int, at: Long = 1000L, row: Int = -1, id: Int = 0) =
        ListScrollProbe.Item(left, right, top, bottom, at, row, id)

    @Test
    fun appliesToListViewEvenWithSmallVerticalBounceDelta() {
        assertTrue(ListScrollProbe.appliesClass("android.widget.ListView", dx = 0, dy = 0, maxScrollY = 0, itemCount = 40, fromIndex = 10))
        // WhatsApp ListView edge/spring bounce: d=0,5 / d=0,-5 / d=0,14 / d=0,-14.
        assertTrue(ListScrollProbe.appliesClass("android.widget.ListView", dx = 0, dy = 5, maxScrollY = 0, itemCount = 40, fromIndex = 10))
        assertTrue(ListScrollProbe.appliesClass("android.widget.ListView", dx = 0, dy = -14, maxScrollY = 0, itemCount = 40, fromIndex = 10))
        assertTrue(ListScrollProbe.appliesClass("android.widget.GridView", dx = -1, dy = 12, maxScrollY = -1, itemCount = 20, fromIndex = 0))
    }

    @Test
    fun doesNotApplyToRecyclerViewOrHorizontalOrPositionList() {
        assertFalse(ListScrollProbe.appliesClass("androidx.recyclerview.widget.RecyclerView", dx = 0, dy = 0, maxScrollY = 0, itemCount = 40, fromIndex = 10))
        assertFalse(ListScrollProbe.appliesClass("android.widget.ListView", dx = 80, dy = 0, maxScrollY = 0, itemCount = 40, fromIndex = 10))
        assertFalse(ListScrollProbe.appliesClass("android.widget.ListView", dx = -80, dy = 0, maxScrollY = 0, itemCount = 40, fromIndex = 10))
        assertFalse(ListScrollProbe.appliesClass("android.widget.ListView", dx = 0, dy = 0, maxScrollY = 500, itemCount = 40, fromIndex = 10))
    }

    @Test
    fun normalScrollDownAndUp() {
        val probe = ListScrollProbe()
        val k = "7/android.widget.ListView"
        assertNull(
            probe.measureItems(
                k, fromIndex = 50, items = listOf(
                    item(300, 1060, 200, 600, at = 1000L),
                    item(20, 780, 620, 1100, at = 1002L),
                )
            )
        )
        // Content moves up by 150 px (user scrolled down).
        assertEquals(
            150,
            probe.measureItems(
                k, fromIndex = 50, items = listOf(
                    item(300, 1060, 50, 450, at = 1110L),
                    item(20, 780, 470, 950, at = 1112L),
                )
            )
        )
        assertEquals(1110L, probe.measuredAt)

        // Content moves down by 200 px (user scrolled up).
        assertEquals(
            -200,
            probe.measureItems(
                k, fromIndex = 50, items = listOf(
                    item(300, 1060, 250, 650, at = 1220L),
                    item(20, 780, 670, 1150, at = 1222L),
                )
            )
        )
    }

    @Test
    fun staleFromIndexDuringUpwardScrollDoesNotJumpBackwards() {
        val probe = ListScrollProbe()
        val k = "7/android.widget.ListView"
        // Previous probe: item 50 (outgoing photo, 868 px tall) and item 51 (incoming text, 170 px tall).
        assertNull(
            probe.measureItems(
                k, fromIndex = 50, items = listOf(
                    item(416, 1080, 250, 1118, at = 1000L),
                    item(26, 512, 1140, 1310, at = 1002L),
                )
            )
        )

        // User scrolls UP (content moves DOWN by 350 px): item 49 enters at the top before getChild() runs,
        // so live children are [item 49, item 50, item 51], while e.fromIndex is still stale at 50!
        // Without geometry/shift check this compared item 50 against item 49 and produced a positive jump.
        assertEquals(
            -350,
            probe.measureItems(
                k, fromIndex = 50, items = listOf(
                    item(288, 890, ListScrollProbe.UNKNOWN, 580, at = 1110L),
                    item(416, 1080, 600, 1468, at = 1112L),
                    item(26, 512, 1490, 1660, at = 1114L),
                )
            )
        )

        // Next event arrives with the updated fromIndex = 49 and another -200 px scroll.
        // Because `from` was aligned to 49 on the previous step, this matches cleanly at err = 0.
        assertEquals(
            -200,
            probe.measureItems(
                k, fromIndex = 49, items = listOf(
                    item(288, 890, 220, 780, at = 1220L),
                    item(416, 1080, 800, 1668, at = 1222L),
                )
            )
        )
    }

    @Test
    fun liveRowIndicesBeatStaleFromIndexEvenForIdenticalBubbles() {
        val probe = ListScrollProbe()
        val k = "7/android.widget.ListView"
        assertNull(
            probe.measureItems(
                k, fromIndex = 10, items = listOf(
                    item(300, 1060, 200, 500, at = 1000L, row = 10),
                    item(300, 1060, 520, 820, at = 1001L, row = 11),
                )
            )
        )
        // Identical-sized bubbles, stale fromIndex = 10, but live rowIndex shows [9, 10, 11].
        assertEquals(
            -260,
            probe.measureItems(
                k, fromIndex = 10, items = listOf(
                    item(300, 1060, 140, 440, at = 1110L, row = 9),
                    item(300, 1060, 460, 760, at = 1111L, row = 10),
                    item(300, 1060, 780, 1080, at = 1112L, row = 11),
                )
            )
        )
    }

    @Test
    fun chatSwitchWithDifferentItemsReturnsNullInsteadOfBogusJump() {
        val probe = ListScrollProbe()
        val k = "7/android.widget.ListView"
        assertNull(
            probe.measureItems(
                k, fromIndex = 20, items = listOf(
                    item(416, 1080, 250, 1118, at = 1000L),
                    item(26, 512, 1140, 1310, at = 1002L),
                )
            )
        )
        // Different chat reuses the same windowId and ListView class, with completely different bubbles.
        assertNull(
            probe.measureItems(
                k, fromIndex = 20, items = listOf(
                    item(24, 900, 300, 520, at = 5000L),
                    item(24, 600, 540, 720, at = 5002L),
                )
            )
        )
    }

    @Test
    fun resetDiscardsPreviousChatState() {
        val probe = ListScrollProbe()
        val k = "7/android.widget.ListView"
        probe.measureItems(k, fromIndex = 10, items = listOf(item(100, 900, 300, 600, at = 1000L)))
        probe.reset()
        // Same geometry after reset: first probe establishes a new baseline and returns null.
        assertNull(probe.measureItems(k, fromIndex = 10, items = listOf(item(100, 900, 500, 800, at = 2000L))))
        assertEquals(100, probe.measureItems(k, fromIndex = 10, items = listOf(item(100, 900, 400, 700, at = 2110L))))
    }

    @Test
    fun singleClippedLargePhotoStillTracksWhenIndexMatches() {
        val probe = ListScrollProbe()
        val k = "7/android.widget.ListView"
        assertNull(
            probe.measureItems(
                k, fromIndex = 5, items = listOf(
                    item(313, 1080, ListScrollProbe.UNKNOWN, 1400, at = 1000L),
                )
            )
        )
        assertEquals(
            240,
            probe.measureItems(
                k, fromIndex = 5, items = listOf(
                    item(313, 1080, ListScrollProbe.UNKNOWN, 1160, at = 1110L),
                )
            )
        )
    }

    @Test
    fun fullWidthClippedPhotoRowsMatchedByNodeIdDoNotJumpBackwards() {
        val probe = ListScrollProbe()
        val k = "7/android.widget.ListView"
        // Exact WhatsApp phone-log failure (12:44:06 / 12:44:09): two full-width (0..1080)
        // clipped photo rows; top child has top=UNKNOWN, bottom child has bottom=UNKNOWN.
        assertNull(
            probe.measureItems(
                k, fromIndex = 50, items = listOf(
                    item(0, 1080, ListScrollProbe.UNKNOWN, 1400, at = 1000L, id = 101),
                    item(0, 1080, 1420, ListScrollProbe.UNKNOWN, at = 1002L, id = 102),
                )
            )
        )
        // User scrolls UP (content moves DOWN by 200 px); new row id=103 enters at top while
        // e.fromIndex is still stale at 50. Without node IDs, both clipped edges agreed on +1064!
        assertEquals(
            -200,
            probe.measureItems(
                k, fromIndex = 50, items = listOf(
                    item(0, 1080, ListScrollProbe.UNKNOWN, 336, at = 1110L, id = 103),
                    item(0, 1080, 356, 1600, at = 1112L, id = 101),
                    item(0, 1080, 1620, ListScrollProbe.UNKNOWN, at = 1114L, id = 102),
                )
            )
        )
    }

    @Test
    fun recycledViewAtOppositeEndDoesNotCorruptNodeIdMatch() {
        val probe = ListScrollProbe()
        val k = "7/android.widget.ListView"
        assertNull(
            probe.measureItems(
                k, fromIndex = 50, items = listOf(
                    item(0, 1080, ListScrollProbe.UNKNOWN, 1200, at = 1000L, id = 101),
                    item(0, 1080, 1220, 1600, at = 1002L, id = 102),
                )
            )
        )
        // Row id=102 scrolled off the bottom and was recycled as the new top row (still id=102),
        // while row id=101 stayed on screen and moved down by 200 px.
        assertEquals(
            -200,
            probe.measureItems(
                k, fromIndex = 50, items = listOf(
                    item(0, 1080, 100, 480, at = 1110L, id = 102),
                    item(0, 1080, 500, 1400, at = 1112L, id = 101),
                )
            )
        )
    }
}
