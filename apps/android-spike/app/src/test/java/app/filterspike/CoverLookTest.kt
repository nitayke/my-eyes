package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.sin

/** How a cover looks: the page's shade, corners like the photo's own, and nothing of the photo left open or readable. */
class CoverLookTest {
    private val white = rgb(255, 255, 255)
    private val dark = rgb(36, 37, 38)

    /** 0xAABBGGRR, as the frames are. */
    private fun rgb(r: Int, g: Int, b: Int) = (0xFF shl 24) or (b shl 16) or (g shl 8) or r

    /** A picture with colours that are nowhere those of a page. */
    private fun picture(x: Int, y: Int) = rgb(150 + (60 * sin(x / 31.0)).toInt(), 110 + (50 * sin(y / 23.0)).toInt(), 90 + (40 * sin((x + y) / 17.0)).toInt())

    /** A page with a photo at [box] whose corners have the radius [r]. */
    private fun page(back: Int, box: IntArray, r: Float, w: Int = 540, h: Int = 700, photo: (Int, Int) -> Int = ::picture): CoverLook.Frame {
        val px = IntArray(w * h) { back }
        for (y in box[1] until box[3]) for (x in box[0] until box[2]) if (x in 0 until w && y in 0 until h && inRound(x, y, box, r)) px[y * w + x] = photo(x, y)
        return CoverLook.Frame(px, w, h)
    }

    /** The middle of the pixel is inside the rounded box. */
    private fun inRound(x: Int, y: Int, b: IntArray, r: Float): Boolean {
        val dx = maxOf(b[0] + r - (x + 0.5f), x + 0.5f - (b[2] - r), 0f); val dy = maxOf(b[1] + r - (y + 0.5f), y + 0.5f - (b[3] - r), 0f)
        return x >= b[0] && x < b[2] && y >= b[1] && y < b[3] && dx * dx + dy * dy <= r * r
    }

    /** Pixels of the box that a cover with this look leaves open although they are not the page's. */
    private fun open(f: CoverLook.Frame, box: IntArray, look: CoverLook, back: Int): Int {
        var n = 0
        for (y in box[1] until box[3]) for (x in box[0] until box[2]) if (!inRound(x, y, box, look.radius) && f.at(x, y) != back) n++
        return n
    }

    @Test fun aSquarePhotoGetsASquareCover() {
        for (off in -3..3) {
            val f = page(white, intArrayOf(60, 80, 460, 500), 0f)
            val box = intArrayOf(60 - off, 80 - off, 460 + off, 500 + off)
            val l = CoverLook.of(f, box, white)
            assertEquals("box $off px off", 0, open(f, box, l, white))
            if (off <= 0) assertEquals(0f, l.radius)
        }
    }

    @Test fun roundCornersAreFollowedAndNothingOfThePhotoStaysOpen() {
        for (back in intArrayOf(white, dark)) for (r in intArrayOf(10, 16, 24, 33, 44, 66)) for (off in -2..3) {
            val f = page(back, intArrayOf(60, 80, 460, 500), r.toFloat())
            val box = intArrayOf(60 - off, 80 - off, 460 + off, 500 + off)
            val l = CoverLook.of(f, box, back)
            assertEquals("radius $r, box $off px off: got ${l.radius}", 0, open(f, box, l, back))
            if (off == 0) assertTrue("radius $r: got ${l.radius}", l.radius in r * 0.7f - 1..r * 1.05f)
        }
    }

    @Test fun aRoundPhotoGetsARoundCover() {
        val box = intArrayOf(100, 100, 340, 340)
        val f = page(white, box, 120f)
        val l = CoverLook.of(f, box, white)
        assertEquals(0, open(f, box, l, white))
        assertTrue("got ${l.radius}", l.radius > 95)
    }

    @Test fun cornersThatDifferOrAreHiddenAreSquare() {
        // A black photo on a black page: where it ends cannot be seen, so nothing is left out.
        val box = intArrayOf(60, 80, 460, 500)
        val night = rgb(0, 0, 0)
        assertEquals(0f, CoverLook.of(page(night, box, 24f) { _, _ -> rgb(4, 4, 6) }, box, night).radius)
        // Rounded on one side only.
        val f = page(white, box, 30f)
        for (y in 80 until 200) for (x in 60 until 460) f.px[y * f.w + x] = picture(x, y)
        assertEquals(0f, CoverLook.of(f, box, white).radius)
        // Round photos beside each other, as in a gallery: no plain page around them.
        val g = page(white, box, 24f)
        for (y in 0 until g.h) for (x in 0 until g.w) if (x < 58 || x >= 462) g.px[y * g.w + x] = picture(x + 7, y)
        assertEquals(0, open(g, box, CoverLook.of(g, box, white), white))
    }

    @Test fun theCornersOfAPhotoThatIsCutAreThoseThatAreSeen() {
        // Its upper part is under the app's bar.
        val f = page(white, intArrayOf(60, -200, 460, 300), 24f)
        val box = intArrayOf(60, 0, 460, 300)
        val l = CoverLook.of(f, box, white, openTop = true)
        assertTrue("got ${l.radius}", l.radius > 16)
        assertEquals("square if it were whole", 0f, CoverLook.of(f, box, white).radius)
    }

    @Test fun thePlainCoverIsAShadeOfThePage() {
        val box = intArrayOf(60, 80, 460, 500)
        fun mean(l: CoverLook, a: IntArray) = a.sumOf { (((it shr 16) and 255) + ((it shr 8) and 255) + (it and 255)) / 3.0 } / a.size
        val day = CoverLook.of(page(white, box, 0f), box, white)
        assertTrue(day.light)
        assertTrue("a little darker than white: ${mean(day, day.plate)}", mean(day, day.plate) in 215.0..240.0)
        val night = CoverLook.of(page(dark, box, 0f), box, dark)
        assertTrue(!night.light)
        assertTrue("a little lighter than the dark page: ${mean(night, night.plate)}", mean(night, night.plate) in 45.0..75.0)
        val black = CoverLook.of(page(rgb(0, 0, 0), box, 0f), box, rgb(0, 0, 0))
        assertTrue("seen on black too: ${mean(black, black.plate)}", mean(black, black.plate) in 22.0..45.0)
        for (l in listOf(day, night, black)) {
            assertTrue("opaque", (l.plate + l.field).all { (it ushr 24) == 255 })
            val g = l.plate.map { (it shr 8) and 255 }
            assertTrue("calm: ${g.max() - g.min()} levels", g.max() - g.min() <= 26)
        }
    }

    @Test fun insideACardOrABubbleThatIsThePage() {
        // A green bubble around the photo, on a beige page.
        val box = intArrayOf(60, 80, 460, 500)
        val beige = rgb(239, 234, 226); val green = rgb(217, 253, 211)
        val f = page(beige, intArrayOf(46, 66, 474, 540), 0f) { _, _ -> green }
        for (y in 80 until 500) for (x in 60 until 460) f.px[y * f.w + x] = picture(x, y)
        val p = CoverLook.of(f, box, beige).plate.first()
        assertTrue("greenish", ((p shr 8) and 255) > ((p shr 16) and 255) + 6)
    }

    /** Whatever is finer than a sixth of the photo is gone from the blurred cover: no shape can be read in it. */
    @Test fun theBlurredCoverTellsNoShape() {
        val box = intArrayOf(20, 20, 500, 500)
        for (period in intArrayOf(20, 40, 60, 80)) for (upright in booleanArrayOf(true, false)) {
            val f = page(white, box, 0f) { x, y -> if ((if (upright) x else y) / (period / 2) % 2 == 0) rgb(20, 20, 20) else rgb(235, 235, 235) }
            val l = CoverLook.of(f, box, white)
            // Away from the sheen that goes from top to bottom: along a row and along a column.
            val g = l.field.map { (it shr 8) and 255 }
            val row = (0 until l.w).map { g[l.h / 2 * l.w + it] }; val col = (0 until l.h).map { g[it * l.w + l.w / 2] }
            assertTrue("stripes of $period px: ${row.max() - row.min()}, ${col.max() - col.min()} of 215 levels", row.max() - row.min() <= 20 && col.max() - col.min() <= 26)
        }
        // And it is soft: no step between two neighbours, even for a photo that is half black, half white.
        val f = page(white, box, 0f) { x, _ -> if (x < 260) rgb(0, 0, 0) else rgb(255, 255, 255) }
        val l = CoverLook.of(f, box, white)
        for (y in 0 until l.h) for (x in 1 until l.w) assertTrue(abs(((l.field[y * l.w + x] shr 8) and 255) - ((l.field[y * l.w + x - 1] shr 8) and 255)) <= 16)
    }

    @Test fun thePageIsWhatMostOfTheScreenOutsideThePhotosLooksLike() {
        val photos = listOf(intArrayOf(0, 0, 178, 178), intArrayOf(181, 0, 359, 178), intArrayOf(362, 0, 540, 178), intArrayOf(0, 181, 178, 359))
        val f = page(dark, intArrayOf(0, 0, 0, 0), 0f)
        for (p in photos) for (y in p[1] until p[3]) for (x in p[0] until p[2]) f.px[y * f.w + x] = picture(x, y)
        for (y in 400 until 420) for (x in 30 until 500) f.px[y * f.w + x] = white      // a line of text
        assertEquals(dark, CoverLook.page(f, intArrayOf(0, 0, 540, 700), photos))
        // Nothing but photo: a dark surface.
        val p = CoverLook.page(f, intArrayOf(0, 0, 540, 700), listOf(intArrayOf(0, 0, 540, 700)))
        assertTrue((p and 255) < 40)
    }
}
