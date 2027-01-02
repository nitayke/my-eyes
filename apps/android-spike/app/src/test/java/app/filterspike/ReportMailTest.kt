package app.filterspike

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ReportMailTest {

    @Test
    fun cropBoundsSubtractsWindowOriginAndClamps() {
        val box = ReportMail.cropBounds(
            screenLeft = 100, screenTop = 300, screenRight = 700, screenBottom = 1100,
            winLeft = 0, winTop = 100, bmpWidth = 1080, bmpHeight = 900,
        )
        assertArrayEquals(intArrayOf(100, 200, 700, 900), box)
    }

    @Test
    fun cropBoundsReturnsNullWhenOutsideOrTooSmall() {
        assertNull(ReportMail.cropBounds(1200, 0, 1400, 200, 0, 0, 1080, 1920))
        assertNull(ReportMail.cropBounds(10, 10, 15, 15, 0, 0, 1080, 1920))
        assertNull(ReportMail.cropBounds(0, 0, 100, 100, 0, 0, 0, 100))
    }

    @Test
    fun scaledSizeNeverUpscalesAndPreservesAspect() {
        assertEquals(400 to 300, ReportMail.scaledSize(400, 300, 1080))
        assertEquals(1080 to 540, ReportMail.scaledSize(2160, 1080, 1080))
        assertEquals(540 to 1080, ReportMail.scaledSize(1080, 2160, 1080))
    }

    @Test
    fun reportButtonShownOnlyAfterRevealAndNeverOnSureNudity() {
        assertTrue(ReportMail.shouldShowReportButton(revealed = true, sure = false, hasEmail = true, coverWidthPx = 300, buttonPx = 100))
        assertFalse(ReportMail.shouldShowReportButton(revealed = false, sure = false, hasEmail = true, coverWidthPx = 300, buttonPx = 100))
        assertFalse(ReportMail.shouldShowReportButton(revealed = true, sure = true, hasEmail = true, coverWidthPx = 300, buttonPx = 100))
        assertFalse(ReportMail.shouldShowReportButton(revealed = true, sure = false, hasEmail = false, coverWidthPx = 300, buttonPx = 100))
        assertFalse(ReportMail.shouldShowReportButton(revealed = true, sure = false, hasEmail = true, coverWidthPx = 150, buttonPx = 100))
    }
}
