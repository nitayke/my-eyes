package app.filterspike

import app.filterspike.WhatsAppPhotos.Found
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class WhatsAppPhotosTest {
    private val screen = intArrayOf(0, 104, 1080, 2416)
    private val chat = intArrayOf(0, 260, 1080, 2250)
    private val wallpaper = Found(intArrayOf(0, 104, 1080, 2416), false)
    private fun r(vararg v: Int) = v
    private fun pick(found: List<Found>, lists: List<IntArray>, hasInput: Boolean = false) = WhatsAppPhotos.pick(found, lists, screen, hasInput, 180)

    @Test fun `an opened photo above a strip of thumbnails is judged`() {
        val photo = r(0, 348, 1080, 1740)
        val got = pick(listOf(Found(photo, false), Found(r(0, 2200, 150, 2350), true)), listOf(r(0, 2200, 1080, 2350)))!!
        assertEquals(1, got.size)
        assertArrayEquals(photo, got[0])
    }

    @Test fun `in a chat only the photos in the list, not the wallpaper`() {
        val photo = r(300, 500, 1040, 1300)
        val got = pick(listOf(wallpaper, Found(photo, true)), listOf(chat), hasInput = true)!!
        assertEquals(1, got.size)
        assertArrayEquals(photo, got[0])
    }

    @Test fun `a chat with the keyboard open is still a chat`() {
        val photo = r(300, 500, 1040, 900)
        val got = pick(listOf(wallpaper, Found(photo, true)), listOf(r(0, 260, 1080, 1100)), hasInput = true)!!
        assertEquals(1, got.size)
        assertArrayEquals(photo, got[0])
    }

    @Test fun `a chat without photos has none`() {
        assertEquals(0, pick(listOf(wallpaper), listOf(chat), hasInput = true)!!.size)
    }

    @Test fun `a full screen pager whose photo is no image view asks the map`() {
        assertNull(pick(emptyList(), listOf(screen)))
    }

    @Test fun `without a list the large images, else the map`() {
        assertEquals(1, pick(listOf(wallpaper, Found(r(0, 104, 130, 230), false)), emptyList())!!.size)
        assertNull(pick(listOf(Found(r(0, 104, 130, 230), false)), emptyList()))
    }

    @Test fun `an image inside another one is dropped, the same one twice is not`() {
        val big = r(100, 400, 1000, 1300)
        val got = pick(listOf(Found(big, true), Found(r(200, 500, 400, 700), true)), listOf(chat), hasInput = true)!!
        assertEquals(1, got.size)
        assertArrayEquals(big, got[0])
    }
}
