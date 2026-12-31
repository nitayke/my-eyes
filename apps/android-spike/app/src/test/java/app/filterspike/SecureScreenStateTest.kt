package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Pure unit tests for [SecureScreenState] (`SecureGate` state machine) and [Overlay.buttonDelayMs]. */
class SecureScreenStateTest {

    @Test
    fun splashGracePeriodDelaysPromptAndResetsWhenNormalScreenCaptures() {
        val s = SecureScreenState(graceMs = 1500L, leaveAgainMs = 3000L)
        // TikTok FLAG_SECURE splash at t=1000: waits 1550 ms instead of prompting immediately.
        val first = s.onRefused(
            kind = "com.zhiliaoapp.musically",
            nowMs = 1000L,
            gateKey = null,
            isHomeOrSystem = false,
            mayShowSecure = true,
            rememberedAnswer = null,
        )
        assertEquals(SecureScreenState.Action.WaitGrace(1550L), first)

        // Splash ends at t=1800 and a normal window capture succeeds: grace period resets completely.
        assertEquals(SecureScreenState.ClearStep.NONE, s.onWindowCaptureSucceeded("com.zhiliaoapp.musically", gateKey = null, gateShown = false))
        assertNull(s.seenKind)

        // A real protected screen sustained past 1500 ms prompts the user.
        s.onRefused("com.whatsapp/profile", 3000L, null, isHomeOrSystem = false, mayShowSecure = true, rememberedAnswer = null)
        val afterGrace = s.onRefused("com.whatsapp/profile", 4500L, null, isHomeOrSystem = false, mayShowSecure = true, rememberedAnswer = null)
        assertEquals(SecureScreenState.Action.Ask(autoBack = false), afterGrace)
    }

    @Test
    fun whatsAppSingleIntermediateChatCaptureDoesNotForgetApprovedProfilePhoto() {
        val s = SecureScreenState()
        val kind = "com.whatsapp/profile"
        s.onRefused(kind, 1000L, null, isHomeOrSystem = false, mayShowSecure = true, rememberedAnswer = null)
        s.onRefused(kind, 2600L, null, isHomeOrSystem = false, mayShowSecure = true, rememberedAnswer = null)
        // User taps "Show anyway" on the avatar popup:
        s.onUserAnswer(kind, show = true, nowMs = 2700L)
        assertEquals(kind, s.shownKind)

        // One lucky capture of the chat list while popup transitions to full-screen viewer: streak=1, must NOT clear!
        assertEquals(SecureScreenState.ClearStep.NONE, s.onWindowCaptureSucceeded(kind, gateKey = null, gateShown = false))
        assertEquals(kind, s.shownKind)

        // Full-screen profile viewer refuses capture next: AlreadyHandled (no duplicate prompt!).
        assertEquals(
            SecureScreenState.Action.AlreadyHandled,
            s.onRefused(kind, 3100L, gateKey = null, isHomeOrSystem = false, mayShowSecure = true, rememberedAnswer = null),
        )

        // Leaving profile viewer: two consecutive normal captures of same kind OR one capture of another kind clears it.
        assertEquals(SecureScreenState.ClearStep.NONE, s.onWindowCaptureSucceeded(kind, gateKey = null, gateShown = false))
        assertEquals(SecureScreenState.ClearStep.CLEARED, s.onWindowCaptureSucceeded(kind, gateKey = null, gateShown = false))
        assertNull(s.shownKind)
    }

    @Test
    fun rememberedBackDoesNotLoopInfinitelyWhenPreviousScreenIsAlsoProtected() {
        val s = SecureScreenState(graceMs = 1500L, leaveAgainMs = 3000L)
        val kind = "com.android.chrome"
        s.onRefused(kind, 1000L, null, isHomeOrSystem = false, mayShowSecure = true, rememberedAnswer = false)
        // Past grace at t=2600: remembered "back" triggers autoBack = true once.
        val a1 = s.onRefused(kind, 2600L, null, isHomeOrSystem = false, mayShowSecure = true, rememberedAnswer = false)
        assertEquals(SecureScreenState.Action.Ask(autoBack = true), a1)

        // Previous tab is also incognito (refused again 400 ms later at t=3000): shows gate WITHOUT pressing Back again!
        val a2 = s.onRefused(kind, 3000L, gateKey = null, isHomeOrSystem = false, mayShowSecure = true, rememberedAnswer = false)
        assertEquals(SecureScreenState.Action.Ask(autoBack = false), a2)

        // After LEAVE_AGAIN_MS (3000 ms) has elapsed, autoBack is allowed again.
        val a3 = s.onRefused(kind, 5700L, gateKey = null, isHomeOrSystem = false, mayShowSecure = true, rememberedAnswer = false)
        assertEquals(SecureScreenState.Action.Ask(autoBack = true), a3)
    }

    @Test
    fun continuousScrollExtendsEyeButtonDelayToAvoidBetweenSwipeJank() {
        assertEquals(Overlay.BUTTON_DELAY_MS, revealButtonDelayMs(continuousScroll = false, lastScrollMoveAt = 1000L, nowMs = 1100L))
        assertTrue(revealButtonDelayMs(continuousScroll = true, lastScrollMoveAt = 1000L, nowMs = 1500L) > Overlay.BUTTON_DELAY_MS)
        assertEquals(Overlay.BUTTON_CONTINUOUS_DELAY_MS, revealButtonDelayMs(continuousScroll = true, lastScrollMoveAt = 1000L, nowMs = 1500L))
        // Once the continuous scroll window expires, falls back to normal delay:
        assertEquals(Overlay.BUTTON_DELAY_MS, revealButtonDelayMs(continuousScroll = true, lastScrollMoveAt = 1000L, nowMs = 3000L))
        assertFalse(Overlay.BUTTON_CONTINUOUS_DELAY_MS <= Overlay.BUTTON_DELAY_MS)
    }
}
