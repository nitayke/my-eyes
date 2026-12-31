package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Pure unit tests for [EmptyWindowFallback] (HyperOS first-enable empty `windows` list). */
class EmptyWindowFallbackTest {
    private val systemOverlays = setOf("com.android.systemui", "miui.systemui.plugin")
    private val launchers = setOf("com.miui.home", "com.sec.android.app.launcher")

    private fun decide(
        currentPkg: String = "com.android.chrome",
        rootPkg: String? = "com.android.chrome",
        rootWindowId: Int = 42,
        lastAppWindowId: Int = EmptyWindowFallback.NO_WINDOW_ID,
        keyguardLocked: Boolean = false,
        nowMs: Long = 5000L,
        blockedUntilMs: Long = 0L,
    ) = EmptyWindowFallback.decide(
        currentPkg = currentPkg,
        rootPkg = rootPkg,
        rootWindowId = rootWindowId,
        lastAppWindowId = lastAppWindowId,
        keyguardLocked = keyguardLocked,
        nowMs = nowMs,
        windowFallbackBlockedUntilMs = blockedUntilMs,
        isNoApp = { it == "app.enay" || it in systemOverlays || it.contains("inputmethod") },
        isHomeOrSystem = { it in systemOverlays || it in launchers },
        isExcluded = { FilterService.isExcludedPackage(it) },
    )

    @Test
    fun neverFallsBackToDisplayCaptureWhenRootIsNullOrSystemUiOrLauncher() {
        // Null root with no known windowId: must NOT capture full display!
        assertEquals(
            EmptyWindowFallback.Decision.NothingToScan,
            decide(currentPkg = "com.android.chrome", rootPkg = null, rootWindowId = -1, lastAppWindowId = -1),
        )
        // Null root when window capture was temporarily blocked: must NOT capture full display!
        assertEquals(
            EmptyWindowFallback.Decision.NothingToScan,
            decide(currentPkg = "com.android.chrome", rootPkg = null, rootWindowId = -1, lastAppWindowId = 17, nowMs = 1000L, blockedUntilMs = 3000L),
        )
        // Notification shade / SystemUI active over Chrome: must NOT capture display or Chrome's old window!
        assertEquals(
            EmptyWindowFallback.Decision.NothingToScan,
            decide(currentPkg = "com.android.chrome", rootPkg = "com.android.systemui", rootWindowId = 99, lastAppWindowId = 17),
        )
        // Home launcher active: must NOT capture!
        assertEquals(
            EmptyWindowFallback.Decision.NothingToScan,
            decide(currentPkg = "com.android.chrome", rootPkg = "com.miui.home", rootWindowId = 3, lastAppWindowId = 17),
        )
    }

    @Test
    fun neverCapturesKeyguardOrExcludedBankingApp() {
        assertEquals(
            EmptyWindowFallback.Decision.NothingToScan,
            decide(keyguardLocked = true),
        )
        // User switched to a bank while `windows` was empty and before any event updated currentPkg:
        assertEquals(
            EmptyWindowFallback.Decision.NothingToScan,
            decide(currentPkg = "com.android.chrome", rootPkg = "com.ideomobile.hapoalim", rootWindowId = 55, lastAppWindowId = 42),
        )
    }

    @Test
    fun nullRootWithKnownAppWindowTriesWindowCaptureOnlyWithoutDisplayFallback() {
        val d = decide(currentPkg = "com.android.chrome", rootPkg = null, rootWindowId = -1, lastAppWindowId = 17)
        assertTrue(d is EmptyWindowFallback.Decision.CaptureWindow)
        val cw = d as EmptyWindowFallback.Decision.CaptureWindow
        assertEquals("com.android.chrome", cw.appPkg)
        assertEquals(17, cw.windowId)
        assertFalse("must not fall back to full display if root is null", cw.allowDisplayOnFailure)
    }

    @Test
    fun verifiedRootAppAllowsWindowCaptureAndDisplayFallbackAndAdoptsNewApp() {
        val d = decide(currentPkg = "", rootPkg = "com.instagram.android", rootWindowId = 88)
        assertEquals(
            EmptyWindowFallback.Decision.CaptureWindow(
                appPkg = "com.instagram.android",
                windowId = 88,
                useRootBounds = true,
                allowDisplayOnFailure = true,
            ),
            d,
        )
        // When window capture is temporarily blocked, verified active root may use display capture:
        assertEquals(
            EmptyWindowFallback.Decision.CaptureDisplay("com.instagram.android"),
            decide(currentPkg = "com.instagram.android", rootPkg = "com.instagram.android", rootWindowId = 88, nowMs = 1000L, blockedUntilMs = 2500L),
        )
    }
}
