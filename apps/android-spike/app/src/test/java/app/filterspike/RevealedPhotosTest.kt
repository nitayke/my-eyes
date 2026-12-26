package app.filterspike

import app.filterspike.RevealedPhotos.Companion.isMoreOf
import app.filterspike.RevealedPhotos.Print
import kotlin.math.sin
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RevealedPhotosTest {

    private val n = RevealedPhotos.DRAWN

    /**
     * A made-up photo as [PhotoPrinter] draws it: [seed] is what it shows. The finder's box is off by [off] of the photo's size, and [hour] paints a small white
     * line in the lower corner, as a chat does.
     */
    private fun photo(seed: Int, w: Int = 600, h: Int = 800, off: Double = 0.0, hour: Boolean = false, contrast: Double = 70.0): Print {
        val px = IntArray(n * n) { i ->
            val x = off + (1 - 2 * off) * (i % n + .5) / n
            val y = off + (1 - 2 * off) * (i / n + .5) / n
            fun channel(k: Int) = (128 + contrast * sin(x * (5 + seed) + k * seed) * sin(y * (4 + 2 * seed) + k) + contrast / 3 * sin((x + y) * 90 + k)).toInt().coerceIn(0, 255)
            if (hour && x > .82 && y > .93) 0xFFFFFFFF.toInt() else (0xFF shl 24) or (channel(1) shl 16) or (channel(2) shl 8) or channel(3)
        }
        return Print(w, h, RevealedPhotos.cells(px))
    }

    @Test
    fun anOpenedPhoto_isKnownAgain() {
        val opened = RevealedPhotos()
        assertFalse("nothing was opened", opened.has(photo(1)))
        opened.add(photo(1))
        assertTrue(opened.has(photo(1)))
        assertTrue("found three pixels off", opened.has(photo(1, w = 594, h = 794, off = .005)))
        assertTrue("the same photo on the whole screen", opened.has(photo(1, w = 1080, h = 1440)))
        assertTrue("in a chat, with the hour on it", opened.has(photo(1, w = 460, h = 612, hour = true)))
    }

    @Test
    fun anotherPhoto_staysCovered() {
        val opened = RevealedPhotos()
        opened.add(photo(1))
        for (k in 2..9) assertFalse("photo $k", opened.has(photo(k)))
        assertFalse("the same picture in another shape is cut or stretched", opened.has(photo(1, w = 600, h = 600)))
        assertFalse("much closer to it", opened.has(photo(1, off = .1)))
    }

    @Test
    fun coverAgain_andTheScreenGoingOff_forget() {
        val opened = RevealedPhotos()
        opened.add(photo(1)); opened.add(photo(2))
        opened.remove(photo(1, w = 594, h = 794, off = .005))
        assertFalse(opened.has(photo(1)))
        assertTrue(opened.has(photo(2)))
        opened.clear()
        assertTrue(opened.isEmpty)
    }

    @Test
    fun aBlackFrame_opensNothing() {
        val opened = RevealedPhotos()
        opened.add(photo(1, contrast = 0.0))
        assertFalse("every dark picture would look like it", opened.has(photo(2, contrast = 1.5)))
        opened.add(photo(3, contrast = 0.0, hour = true))
        assertFalse("a few words on an empty page are not enough either", opened.has(photo(4, contrast = 1.5, hour = true)))
    }

    @Test
    fun onlyTheLastOnes_areKept() {
        val opened = RevealedPhotos(capacity = 2)
        for (k in 1..3) opened.add(photo(k))
        assertFalse(opened.has(photo(1)))
        assertTrue(opened.has(photo(2)) && opened.has(photo(3)))
    }

    private fun box(l: Int, t: Int, r: Int, b: Int) = floatArrayOf(l.toFloat(), t.toFloat(), r.toFloat(), b.toFloat())

    @Test
    fun aPhotoThatScrollsIn_isFollowed() {
        val half = box(0, 1000, 1080, 1500)
        assertTrue("more of it came from below", isMoreOf(half, box(0, 1000, 1080, 2300)))
        assertTrue("from above, the box a few pixels off", isMoreOf(half, box(4, 200, 1078, 1496)))
        assertFalse("no more than before", isMoreOf(half, box(0, 1003, 1080, 1502)))
        assertFalse("less of it", isMoreOf(half, box(0, 1000, 1080, 1300)))
        assertFalse("both sides grew: not one photo at the edge of the screen", isMoreOf(half, box(0, 600, 1080, 1900)))
        assertFalse("found together with its neighbour", isMoreOf(box(0, 1000, 536, 1500), box(0, 1000, 1080, 1500)))
    }

    @Test
    fun aVideoAMomentLater_isTheSameScene() {
        // The picture moved by 3% and got a little brighter.
        assertTrue(RevealedPhotos.sameScene(photo(1), photo(1, off = .03, contrast = 76.0)))
        for (other in 2..9) assertFalse("picture $other", RevealedPhotos.sameScene(photo(1), photo(other)))
        assertFalse("another shape", RevealedPhotos.sameScene(photo(1), photo(1, w = 800, h = 600)))
    }
}
