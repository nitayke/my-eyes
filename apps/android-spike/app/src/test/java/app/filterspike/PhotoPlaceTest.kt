package app.filterspike

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.sin

/** Remembered photos in a carousel and photos glued to their neighbour ([PhotoPlace]); boxes from the phone log of 24 Dec 2026. */
class PhotoPlaceTest {
    private val w = 1080
    private val h = 2312
    private val view = intArrayOf(0, 104, 1080, 2312)

    /** A made-up photo: smooth shapes with some detail, another one for every [seed]. */
    private fun pixel(seed: Int, x: Int, y: Int): Int {
        val v = 128 + 60 * sin(x / (37.0 + seed * 9) + seed) + 50 * sin(y / (53.0 + seed * 7) + 2 * seed) + 10 * sin((x + y) / 11.0)
        val g = v.toInt().coerceIn(0, 255)
        return (0xFF shl 24) or (g shl 16) or (g shl 8) or g
    }

    private fun screen(vararg photos: Pair<Int, IntArray>): IntArray {
        val raw = IntArray(w * h) { -1 }
        for ((seed, b) in photos) for (y in maxOf(b[1], 0) until minOf(b[3], h)) for (x in maxOf(b[0], 0) until minOf(b[2], w))
            raw[y * w + x] = pixel(seed, x - b[0], y - b[1])
        return raw
    }

    private fun moved(b: IntArray, dx: Int, dy: Int) = intArrayOf(b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)

    private val card = intArrayOf(176, 232, 902, 968)

    private fun find(now: IntArray, expected: Int, sideways: Boolean, was: IntArray = card, seed: Int = 1, nowSeed: Int = 1): IntArray? {
        val grid = PhotoPlace.sample(screen(seed to was), w, was)
        return PhotoPlace.find(grid, PhotoPlace.gridW(was), screen(nowSeed to now), w, h, was, expected, view, sideways)
    }

    private fun near(want: IntArray, got: IntArray?) {
        assertNotNull(got)
        assertTrue("wanted ${want.toList()}, got ${got!!.toList()}", want.indices.all { abs(want[it] - got[it]) <= 4 })
    }

    @Test fun swipedPhotoIsFoundWhereItIs() {
        near(moved(card, -196, 0), find(moved(card, -196, 0), -196, sideways = true))
        near(moved(card, 131, 0), find(moved(card, 131, 0), 131, sideways = true))
        near(moved(card, -650, 0), find(moved(card, -650, 0), -650, sideways = true))   // 252 px still show
    }

    /** One event of the log reported 325 px at once: the frame can be that far from the events. */
    @Test fun lateScrollEventsAreMadeUpFor() {
        near(moved(card, -350, 0), find(moved(card, -350, 0), -90, sideways = true))
        val post = intArrayOf(0, 776, 745, 1416)
        near(moved(post, 0, 64), find(moved(post, 0, 64), 0, sideways = false, was = post))
        near(moved(post, 0, 258), find(moved(post, 0, 258), 0, sideways = false, was = post))
    }

    @Test fun anotherPhotoIsNotTakenForIt() {
        for (other in 2..9) for (dx in listOf(-300, -120, 0, 75, 260))
            assertNull("photo $other at $dx", find(moved(card, dx, 0), dx, sideways = true, nowSeed = other))
    }

    @Test fun flatPhotoAndSliverAreNotSearched() {
        val flat = ByteArray(45 * 46) { 90 }
        assertNull(PhotoPlace.find(flat, 45, IntArray(w * h) { 0x5A5A5A }, w, h, card, -100, view, sideways = true))
        assertNull(find(moved(card, -850, 0), -850, sideways = true))   // 52 px still show
    }

    @Test fun gluedPairIsAnsweredByItsTwoPhotos() {
        val pair = listOf(intArrayOf(0, 840, 745, 1480), intArrayOf(745, 840, 1080, 1480))
        assertEquals(listOf(0, 1), PhotoPlace.explained(intArrayOf(0, 840, 1080, 1512), pair))
        // One of the two alone fills 69%: the region is judged too.
        assertEquals(emptyList<Int>(), PhotoPlace.explained(intArrayOf(0, 840, 1080, 1480), pair.take(1)))
    }

    @Test fun carouselPhotoAnswersWithTheEdgeOfItsNeighbour() {
        assertEquals(listOf(0), PhotoPlace.explained(intArrayOf(0, 232, 835, 968), listOf(intArrayOf(109, 232, 835, 968))))
        assertEquals(emptyList<Int>(), PhotoPlace.explained(intArrayOf(0, 232, 1080, 968), listOf(intArrayOf(400, 232, 1080, 968))))
    }

    @Test fun theSamePhotoCountsOnce() {
        val half = intArrayOf(0, 0, 500, 500)
        assertEquals(emptyList<Int>(), PhotoPlace.explained(intArrayOf(0, 0, 1000, 500), listOf(half, intArrayOf(10, 0, 510, 500))))
    }

    @Test fun onlyNarrowStripsAtTheSideAreStrips() {
        for (s in listOf(intArrayOf(887, 232, 1080, 968), intArrayOf(902, 597, 1080, 968), intArrayOf(0, 232, 176, 968)))
            assertTrue(PhotoPlace.isSideStrip(s, view))
        assertFalse(PhotoPlace.isSideStrip(intArrayOf(745, 872, 1080, 1512), view))   // the right photo of the pair
        assertFalse(PhotoPlace.isSideStrip(intArrayOf(864, 300, 1080, 516), view))    // a five-column gallery
        assertFalse(PhotoPlace.isSideStrip(intArrayOf(400, 232, 580, 968), view))     // not at the side
        assertFalse(PhotoPlace.isSideStrip(intArrayOf(0, 232, 1080, 968), view))
    }

    @Test fun cutPhotosAreKnown() {
        assertTrue(PhotoPlace.cutAbove(intArrayOf(0, 104, 745, 680), view))
        assertTrue(PhotoPlace.cutAbove(intArrayOf(0, 2005, 1080, 2312), view))
        assertFalse(PhotoPlace.cutAbove(card, view))
        assertTrue(PhotoPlace.atOneSide(intArrayOf(0, 232, 464, 964), view))
        assertFalse(PhotoPlace.atOneSide(card, view))
        assertFalse(PhotoPlace.atOneSide(intArrayOf(0, 232, 1080, 968), view))
    }

    @Test fun cutPhotoIsClassifiedAgainOnceSeenWhole() {
        val sliceArea = 1080L * 800
        // Still entering at the bottom edge (<= 1.3x area, still cut): reuse scores to avoid re-classifying every scroll step.
        assertTrue(PhotoPlace.mayReuseGrown(intArrayOf(0, 1312, 1080, 2312), view, wasWhole = false, baseArea = sliceArea, growMax = 1.3))
        // Now completely inside the screen (seen whole, even within 1.3x area): must NOT keep the cut slice's score.
        assertFalse(PhotoPlace.mayReuseGrown(intArrayOf(0, 1100, 1080, 2100), view, wasWhole = false, baseArea = sliceArea, growMax = 1.3))
        // Already classified whole, minor box growth (<= 1.3x): keep reusing.
        assertTrue(PhotoPlace.mayReuseGrown(intArrayOf(0, 1100, 1080, 2100), view, wasWhole = true, baseArea = sliceArea, growMax = 1.3))
        // Past 1.3x growth: always classify again.
        assertFalse(PhotoPlace.mayReuseGrown(intArrayOf(0, 900, 1080, 2100), view, wasWhole = true, baseArea = sliceArea, growMax = 1.3))
    }

    @Test fun sampleReadsWhereDiffLooks() {
        val raw = screen(3 to card)
        val grid = PhotoPlace.sample(raw, w, card)
        assertEquals(0f, PhotoPlace.diff(grid, PhotoPlace.gridW(card), raw, w, h, card, view)!!, 0f)
        assertArrayEquals(grid, PhotoPlace.sample(screen(3 to moved(card, 40, 80)), w, moved(card, 40, 80)))
    }

    /** Eight photos searched for in vain, the worst case of a scan: about 2 ms on the PC, several times that on the phone. */
    @Test fun searchIsCheap() {
        val grid = PhotoPlace.sample(screen(1 to card), w, card); val raw = screen(2 to card)
        fun scan() = repeat(8) { PhotoPlace.find(grid, PhotoPlace.gridW(card), raw, w, h, card, -50, view, true); PhotoPlace.find(grid, PhotoPlace.gridW(card), raw, w, h, card, 0, view, false) }
        repeat(20) { scan() }
        val t = System.nanoTime(); repeat(10) { scan() }
        val ms = (System.nanoTime() - t) / 1e7
        println("search, 8 photos: %.2f ms".format(ms))
        assertTrue("$ms ms", ms < 30)
    }
}
