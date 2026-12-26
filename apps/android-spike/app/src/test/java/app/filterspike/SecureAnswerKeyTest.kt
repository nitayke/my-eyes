package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SecureAnswerKeyTest {

    /** "Don't ask again about a protected screen in X" has to hold for every screen of X. */
    @Test
    fun anApp_isOneAnswer() {
        val a = FilterService.secureAnswerKey("com.example.video/com.example.video.PlayerActivity")
        val b = FilterService.secureAnswerKey("com.example.video/com.example.video.HomeActivity")
        assertEquals("com.example.video", a)
        assertEquals(a, b)
        assertEquals("a browser is one kind already", "com.android.chrome", FilterService.secureAnswerKey("com.android.chrome"))
    }

    /** WhatsApp is asked about by kind of screen: the answer for a profile photo says nothing about a view-once photo. */
    @Test
    fun whatsApp_isOneAnswerPerKindOfScreen() {
        val profile = FilterService.secureAnswerKey("com.whatsapp/profile")
        val media = FilterService.secureAnswerKey("com.whatsapp/com.whatsapp.viewonce.ui.messaging.ViewOnceViewerActivity")
        assertEquals("com.whatsapp/profile", profile)
        assertNotEquals(profile, media)
        assertEquals("com.whatsapp.w4b/profile", FilterService.secureAnswerKey("com.whatsapp.w4b/profile"))
    }

    /** The question belongs to apps where photos are likely; a protected screen of any other app is left alone (user, 26 Dec 2026). */
    @Test
    fun onlyAppsWithPhotos_areAskedAbout() {
        for (pkg in listOf("com.whatsapp", "com.whatsapp.w4b", "com.android.chrome", "org.mozilla.firefox", "com.netflix.mediaclient"))
            assertTrue(pkg, FilterService.mayShowSecureScreens(pkg))
        for (pkg in listOf("com.example.bank", "com.google.android.apps.authenticator2", "com.zhiliaoapp.musically", ""))
            assertFalse(pkg, FilterService.mayShowSecureScreens(pkg))
    }
}
