package app.filterspike

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ScreenshotTest {
    private val screen = intArrayOf(0, 104, 1080, 2416)
    private val avatar = 253
    private fun r(vararg v: Int) = v

    @Test fun `a picture that fills the viewer is opened, one in a chat is not`() {
        assertTrue(Screenshot.isOpened(screen, screen))
        assertTrue(Screenshot.isOpened(r(0, 500, 1080, 1850), screen))
        assertFalse(Screenshot.isOpened(r(300, 500, 1040, 1300), screen))
    }

    @Test fun `the photos of a screenshot are judged one by one`() {
        val found = listOf(r(0, 488, 302, 1352), r(302, 488, 1080, 1352), r(0, 1832, 1080, 2392))
        val parts = Screenshot.parts(screen, found, avatar)!!
        assertEquals(3, parts.size)
        assertArrayEquals(found[0], parts[0])
    }

    @Test fun `one photo stays whole`() {
        assertNull(Screenshot.parts(screen, listOf(r(0, 104, 1080, 2202), r(165, 2202, 782, 2392)), avatar))
    }

    @Test fun `without a photo that can be asked about the picture stays whole`() {
        assertNull(Screenshot.parts(screen, emptyList(), avatar))
        assertNull(Screenshot.parts(screen, listOf(r(0, 200, 200, 400), r(0, 900, 1080, 950)), avatar))
    }

    @Test fun `parts end where the picture ends`() {
        val picture = r(100, 300, 1000, 2300)
        val parts = Screenshot.parts(picture, listOf(r(0, 250, 1080, 900), r(0, 0, 1080, 290)), avatar)!!
        assertEquals(1, parts.size)
        assertArrayEquals(r(100, 300, 1000, 900), parts[0])
    }
}
