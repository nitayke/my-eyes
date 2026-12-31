package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ContentChangeTest {
    private val w = 24
    private val h = 48
    // Content area 1080 x 2304 starting at y=100: each sample cell is 45 x 48 px.
    private val area = intArrayOf(0, 100, 1080, 2404)
    // A video player across the top: y 100..700.
    private val player = intArrayOf(0, 100, 1080, 700)

    private fun grid() = IntArray(w * h) { 0xff000000.toInt() or (it * 3 % 200 shl 8) }

    /** Changes the samples of rows [rows] (all columns). */
    private fun changedRows(rows: IntRange) = grid().also { g -> for (j in rows) for (i in 0 until w) g[j * w + i] = g[j * w + i] xor 0x00ff00ff }

    @Test fun videoFramesInsideThePlayerAreConfined() {
        // Rows 0..11 sample y = 124 .. 652: inside the player.
        assertTrue(ContentChange.confinedToRegions(grid(), changedRows(0..11), w, h, area, listOf(player), 0))
    }

    @Test fun aChangeBelowThePlayerIsNotConfined() {
        val cur = changedRows(0..11).also { it[30 * w + 5] = it[30 * w + 5] xor 0xff }   // far below (y ~ 1564)
        assertFalse(ContentChange.confinedToRegions(grid(), cur, w, h, area, listOf(player), 0))
    }

    @Test fun theMarginTakesAProgressBarJustBelowThePlayer() {
        // Row 12 samples y = 700 (just past the player's bottom edge).
        val cur = changedRows(12..12)
        assertFalse(ContentChange.confinedToRegions(grid(), cur, w, h, area, listOf(player), 0))
        assertTrue(ContentChange.confinedToRegions(grid(), cur, w, h, area, listOf(player), 30))
    }

    @Test fun noChangeOrNoRegionsIsNotConfined() {
        assertFalse(ContentChange.confinedToRegions(grid(), grid(), w, h, area, listOf(player), 0))
        assertFalse(ContentChange.confinedToRegions(grid(), changedRows(0..1), w, h, area, emptyList(), 0))
    }

    @Test fun ambientTintOutsideThePlayerIsIgnored() {
        // Video frames change inside the player; the page around it shifts by a few levels (YouTube ambient mode).
        val cur = changedRows(0..11)
        for (k in 12 * w until w * h) cur[k] = cur[k] + 0x000e0e0e   // +14 on each channel, no overflow in grid()
        assertTrue(ContentChange.confinedToRegions(grid(), cur, w, h, area, listOf(player), 0))
        val tintOnly = grid().also { g -> for (k in g.indices) g[k] = g[k] + 0x000e0e0e }
        assertEquals(0, ContentChange.changedCount(grid(), tintOnly))
    }

    @Test fun mismatchedGridsAreNotComparable() {
        assertFalse(ContentChange.confinedToRegions(IntArray(10), grid(), w, h, area, listOf(player), 0))
        assertEquals(-1, ContentChange.changedCount(IntArray(10), grid()))
        assertEquals(w * 2, ContentChange.changedCount(grid(), changedRows(3..4)))
    }

    @Test fun maskedOwnCoversCountAsUnchanged() {
        val prev = grid()
        val cur = changedRows(0..11)   // changes inside the player area (y 100..700)
        val mask = ContentChange.masked(w, h, area, listOf(player))
        assertNotNull(mask)
        val ignored = ContentChange.ignoring(prev, cur, mask)
        assertEquals(0, ContentChange.changedCount(prev, ignored))
        // A change outside the masked cover is still detected.
        val curWithOutside = changedRows(0..15)
        assertTrue(ContentChange.changedCount(prev, ContentChange.ignoring(prev, curWithOutside, mask)) > 0)
    }

    @Test fun emptyMaskReturnsNullAndLeavesGridUntouched() {
        val prev = grid()
        val cur = changedRows(0..3)
        val mask = ContentChange.masked(w, h, area, emptyList())
        assertEquals(null, mask)
        assertEquals(w * 4, ContentChange.changedCount(prev, ContentChange.ignoring(prev, cur, mask)))
    }

    @Test fun changedShareExcludesMaskedCoversFromDenominator() {
        // Rows 0..35 (75% of the 48-row screen!) are covered by our own masks; the uncovered bottom 25% (rows 36..47)
        // changes completely (e.g. user switched tabs or loaded a new page in DISPLAY_ONLY mode).
        val prev = grid()
        val bigCover = intArrayOf(0, 100, 1080, 1828)   // covers 36 of 48 sample rows (75%)
        val mask = ContentChange.masked(w, h, area, listOf(bigCover))!!
        val rawCur = changedRows(36..47)
        val ignored = ContentChange.ignoring(prev, rawCur, mask)
        // Without passing `masked`, 12/48 = 0.25 (< SCREEN_REPLACED 0.40) failed to detect page replacement;
        // with `masked`, 100% of unmasked samples changed -> share == 1.0f.
        val share = ContentChange.changedShare(prev, ignored, w, h, area, emptyList(), masked = mask)
        assertEquals(1.0f, share, 0.01f)
    }
}
