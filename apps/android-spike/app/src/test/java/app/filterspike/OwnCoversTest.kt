package app.filterspike

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Scans of a display capture that shows our own covers ([OwnCovers]). */
class OwnCoversTest {
    private val min = 253
    private fun r(l: Int, t: Int, rr: Int, b: Int) = intArrayOf(l, t, rr, b)
    private fun mask(c: IntArray, m: Int = 38) = r(c[0] - m, c[1] - m, c[2] + m, c[3] + m)
    private fun plan(regions: List<IntArray>, cover: IntArray, top: Boolean = false, bottom: Boolean = false) =
        OwnCovers.plan(regions, listOf(OwnCovers.Own(cover, top, bottom)), listOf(mask(cover)), min)

    @Test fun coveredPhotoIsNotJudged() {
        val c = r(0, 600, 1080, 1400)
        for (seen in listOf(c, r(20, 630, 1060, 1380), r(0, 590, 1080, 1410))) {
            val p = plan(listOf(seen), c)
            assertTrue(p.classify.isEmpty()); assertTrue(p.grown.isEmpty()); assertFalse(p.drift)
        }
    }

    @Test fun otherPhotosAreClassified() {
        val other = r(0, 1500, 1080, 2200)
        assertEquals(listOf(other), plan(listOf(r(0, 600, 1080, 1400), other), r(0, 600, 1080, 1400)).classify)
        assertEquals(listOf(other), OwnCovers.plan(listOf(other), emptyList(), emptyList(), min).classify)
    }

    /** The photo was cut by the bottom of the screen when it was covered: the cover follows it as it comes in. */
    @Test fun coverGrowsOverTheRestOfItsPhoto() {
        val c = r(0, 1200, 1080, 1700)
        for (seen in listOf(r(0, 1200, 1080, 2300), r(0, 1710, 1080, 2300))) {   // joined to the cover, or only the new part
            val p = plan(listOf(seen), c, bottom = true)
            assertArrayEquals(r(0, 1200, 1080, 2300), p.grown[0]); assertTrue(p.classify.isEmpty())
        }
        val up = plan(listOf(r(0, 300, 1080, 900)), r(0, 500, 1080, 900), top = true)
        assertArrayEquals(r(0, 300, 1080, 900), up.grown[0])
    }

    @Test fun coverDoesNotGrowOverTheNextPhoto() {
        val c = r(0, 700, 1080, 1400)
        // A whole photo was covered; another one touches it.
        val whole = plan(listOf(r(0, 1400, 1080, 2100)), c)
        assertNull(whole.grown[0]); assertEquals(1, whole.classify.size)
        // The covered photo was cut, but the next region starts after a gap.
        val gap = plan(listOf(r(0, 1440, 1080, 2140)), c, bottom = true)
        assertNull(gap.grown[0]); assertEquals(1, gap.classify.size)
        // Another column of a grid.
        val column = plan(listOf(r(540, 700, 1080, 1700)), r(0, 700, 530, 1400), bottom = true)
        assertNull(column.grown[0]); assertEquals(1, column.classify.size)
    }

    /** Two photos joined by the finder, one of them covered: the free part is looked at by itself. */
    @Test fun freePartOfAJoinedRegionIsClassified() {
        val p = plan(listOf(r(0, 600, 1080, 2100)), r(0, 600, 1080, 1300))
        assertEquals(1, p.classify.size)
        assertArrayEquals(r(0, 1338, 1080, 2100), p.classify[0])
    }

    @Test fun aSlippedCoverIsNoticed() {
        assertTrue(plan(listOf(r(0, 700, 1080, 1500)), r(0, 600, 1080, 1400)).drift)
        assertFalse(plan(listOf(r(0, 608, 1080, 1408)), r(0, 600, 1080, 1400)).drift)
    }

    @Test fun ourCoversAreNotAChangeOfTheScreen() {
        val prev = IntArray(100); val area = r(0, 0, 100, 100)
        val cur = prev.copyOf().also { for (k in 0 until 30) it[k] = 0xffffff }     // a cover over the three top rows
        val m = ContentChange.masked(10, 10, area, listOf(r(-5, -5, 105, 30)))
        assertEquals(0, ContentChange.changedCount(prev, ContentChange.ignoring(prev, cur, m)))
        cur[55] = 0xffffff
        assertEquals(1, ContentChange.changedCount(prev, ContentChange.ignoring(prev, cur, m)))
        assertNull(ContentChange.masked(10, 10, area, emptyList()))
        assertEquals(31, ContentChange.changedCount(prev, ContentChange.ignoring(prev, cur, null)))
    }
}
