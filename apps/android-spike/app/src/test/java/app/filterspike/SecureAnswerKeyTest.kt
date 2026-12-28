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

    /** "Don't ask again" came back in WhatsApp when the same question was asked under another window class (user, 28 Dec 2026). */
    @Test
    fun whatsApp_answerDoesNotDependOnTheWindowClass() {
        val key = FilterService::secureAnswerKey
        val media = listOf("", "android.widget.FrameLayout", "com.whatsapp.Conversation", "com.whatsapp.viewonce.ui.messaging.ViewOnceViewerActivity")
        assertEquals(1, media.map { key("com.whatsapp/$it") }.toSet().size)
        val profile = listOf("profile", "com.whatsapp.contact.ui.quickcontact.QuickContactActivity", "com.whatsapp.profile.ui.ViewProfilePhoto", "com.whatsapp.profile.ViewProfilePhoto")
        assertEquals(setOf("com.whatsapp/profile"), profile.map { key("com.whatsapp/$it") }.toSet())
    }

    @Test
    fun whatsApp_dialogDoesNotReplaceTheScreen() {
        val photo = "com.whatsapp.profile.ui.ViewProfilePhoto"
        for (cls in listOf("", "android.widget.FrameLayout", "X.0Ab"))
            assertEquals(photo, FilterService.screenClass("com.whatsapp", cls, photo))
        assertEquals("com.whatsapp.Conversation", FilterService.screenClass("com.whatsapp", "com.whatsapp.Conversation", photo))
        assertEquals("android.widget.FrameLayout", FilterService.screenClass("com.android.chrome", "android.widget.FrameLayout", "x"))
    }

    /** Answers saved per window class before the fix still count; the new one wins, and old ones that disagree ask again. */
    @Test
    fun oldAnswers_stillHold() {
        val key = FilterService::secureAnswerKey
        val old = "com.whatsapp/com.whatsapp.viewonce.ui.messaging.ViewOnceViewerActivity"
        val media = key(old)
        assertEquals(true, secureAnswerIn(mapOf(old to true), media, key))
        assertEquals(false, secureAnswerIn(mapOf(old to true, media to false), media, key))
        assertEquals(null, secureAnswerIn(mapOf(old to true, "com.whatsapp/" to false), media, key))
        assertEquals(null, secureAnswerIn(mapOf("com.whatsapp/profile" to true), media, key))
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
