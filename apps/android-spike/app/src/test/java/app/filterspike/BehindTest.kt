package app.filterspike

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** Covers around a menu, a dialog or a sheet ([Behind]). */
class BehindTest {
    private val solid = 0xFF202020.toInt()
    private val shadow = 0x30000000
    private val screen = intArrayOf(0, 0, 1080, 2400)
    private val photo = intArrayOf(0, 400, 1080, 1400)

    /** A window of [w] x [h] at ([x], [y]) that is empty but for [boxes] (screen coordinates). */
    private fun window(w: Int, h: Int, x: Int, y: Int, vararg boxes: IntArray, color: Int = solid): Behind.Picture {
        val px = IntArray(w * h)
        for (b in boxes) for (j in b[1] until b[3]) for (i in b[0] until b[2]) px[(j - y) * w + i - x] = color
        return Behind.Picture(px, w, h, x, y)
    }
    private fun large(vararg boxes: IntArray, color: Int = solid) = window(1080, 2400, 0, 0, *boxes, color = color)
    private fun left(w: Behind.Picture) = Behind.around(listOf(photo), w, screen)?.single()?.map { it.toList() }
    private val all = listOf(photo.toList())

    @Test
    fun anotherScreenHidesEverything() = assertNull(left(large(screen)))

    @Test
    fun aScreenWithAHoleForAVideoIsAnotherScreenToo() {
        // The player (y 100..1000) has no picture yet; everything else of the new screen is there.
        assertNull(left(large(intArrayOf(0, 0, 1080, 100), intArrayOf(0, 1000, 1080, 2400))))
    }

    @Test
    fun aLargeWindowThatIsNotDrawnYetLeavesNothingForNow() {
        assertEquals(emptyList<List<Int>>(), left(large()))
        assertEquals(emptyList<List<Int>>(), left(window(1080, 2300, 0, 100)))
    }

    @Test
    fun aDialogThatDoesNotTouchThePhotoLeavesItsCoverWhole() {
        assertEquals(all, left(large(intArrayOf(80, 1600, 1000, 2100))))
        assertEquals(all, left(window(920, 500, 80, 1600, intArrayOf(80, 1600, 1000, 2100))))
    }

    @Test
    fun aSheetLeavesThePartAboveIt() = assertEquals(listOf(listOf(0, 400, 1080, 1000)), left(large(intArrayOf(0, 1000, 1080, 2400))))

    @Test
    fun aMenuInTheMiddleLeavesFourStrips() {
        val strips = listOf(listOf(0, 400, 1080, 640), listOf(0, 1120, 1080, 1400), listOf(0, 640, 600, 1120), listOf(1000, 640, 1080, 1120))
        // A menu's window is as large as the menu. Before it is drawn its place is known already: the menu must not come up under a cover.
        assertEquals(strips, left(window(400, 480, 600, 640, intArrayOf(600, 640, 1000, 1120))))
        assertEquals(strips, left(window(400, 480, 600, 640)))
        assertEquals(1080 * 1000 - 400 * 480, strips.sumOf { (it[2] - it[0]) * (it[3] - it[1]) })
    }

    @Test
    fun theShadowOfAMenuHidesNothing() {
        // The picture of a window with a shadow is larger than the menu.
        val px = window(480, 560, 560, 600, intArrayOf(560, 600, 1040, 1160), color = shadow)
        for (j in 40 until 520) for (i in 40 until 440) px.px[j * 480 + i] = solid
        assertEquals(listOf(listOf(0, 400, 1080, 640), listOf(0, 1120, 1080, 1400), listOf(0, 640, 600, 1120), listOf(1000, 640, 1080, 1120)), left(px))
    }

    @Test
    fun aSheetWithDimmedBackdropScrimStillLeavesCoversAboveIt() {
        // ModalBottomSheet / AlertDialog full-screen window: 50-60% dark scrim (alpha 0x80..0x99) over the top,
        // opaque sheet card (alpha 0xFF) from y=1000..2400. Underlying covers above y=1000 must stay covered!
        for (scrim in listOf(0x80000000.toInt(), 0x99000000.toInt(), 0xB0000000.toInt())) {
            val w = large(screen, color = scrim)
            for (j in 1000 until 2400) for (i in 0 until 1080) w.px[j * 1080 + i] = solid
            assertEquals(listOf(listOf(0, 400, 1080, 1000)), left(w))
        }
    }

    @Test
    fun stripsTooThinToShowAnythingAreLeftOut() {
        assertEquals(listOf(listOf(0, 400, 1080, 800)), Behind.minus(photo, intArrayOf(10, 800, 1066, 1390)).map { it.toList() })
        assertArrayEquals(photo, Behind.minus(photo, null).single())
        assertArrayEquals(photo, Behind.minus(photo, intArrayOf(0, 1400, 1080, 2400)).single())
    }
}
