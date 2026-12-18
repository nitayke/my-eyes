package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ContentChangeTest {
    private val w = 24
    private val h = 48
    // Content area 1080 x 2304 starting at y=100: each sample cell is 45 x 48 px.
    private val area = intArrayOf(0, 100, 1080, 2404)
    // A video player across the top: y 100..700.
    private val player = intArrayOf(0, 100, 1080, 700)

    private fun grid() = IntArray(w * h) { it }

    /** Changes the samples of rows [rows] (all columns). */
    private fun changedRows(rows: IntRange) = grid().also { g -> for (j in rows) for (i in 0 until w) g[j * w + i] = -1 }

    @Test fun videoFramesInsideThePlayerAreConfined() {
        // Rows 0..11 sample y = 124 .. 652: inside the player.
        assertTrue(ContentChange.confinedToRegions(grid(), changedRows(0..11), w, h, area, listOf(player), 0))
    }

    @Test fun aChangeBelowThePlayerIsNotConfined() {
        val cur = changedRows(0..11).also { it[30 * w + 5] = -1 }   // a sample far below (y ~ 1564)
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

    @Test fun mismatchedGridsAreNotComparable() {
        assertFalse(ContentChange.confinedToRegions(IntArray(10), grid(), w, h, area, listOf(player), 0))
        assertEquals(-1, ContentChange.changedCount(IntArray(10), grid()))
        assertEquals(w * 2, ContentChange.changedCount(grid(), changedRows(3..4)))
    }
}
