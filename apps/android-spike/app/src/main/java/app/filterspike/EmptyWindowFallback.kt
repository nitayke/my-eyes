package app.filterspike

/**
 * Pure decision logic when `AccessibilityService.getWindows()` returns an empty list on first enable (HyperOS bug).
 *
 * Ensures the service NEVER falls back to a full-screen display capture when `rootInActiveWindow` is null, SystemUI,
 * the lock screen, a home launcher, or an excluded banking/HMO/government app, and adopts a newly discovered foreground
 * app package before deciding.
 */
object EmptyWindowFallback {
    const val NO_WINDOW_ID = -1

    sealed class Decision {
        data object NothingToScan : Decision()
        data class CaptureWindow(
            val appPkg: String,
            val windowId: Int,
            val useRootBounds: Boolean,
            /** Display fallback on window-capture error is allowed ONLY when [rootInActiveWindow] positively belongs to [appPkg]. */
            val allowDisplayOnFailure: Boolean,
        ) : Decision()
        data class CaptureDisplay(val appPkg: String) : Decision()
    }

    fun decide(
        currentPkg: String,
        rootPkg: String?,
        rootWindowId: Int,
        lastAppWindowId: Int,
        keyguardLocked: Boolean,
        nowMs: Long,
        windowFallbackBlockedUntilMs: Long,
        isNoApp: (String) -> Boolean,
        isHomeOrSystem: (String) -> Boolean,
        isExcluded: (String) -> Boolean,
    ): Decision {
        if (keyguardLocked) return Decision.NothingToScan
        // If rootInActiveWindow reports SystemUI, launcher, or an excluded app, never scan or capture the display.
        if (rootPkg != null && (isExcluded(rootPkg) || isHomeOrSystem(rootPkg))) {
            return Decision.NothingToScan
        }
        val appPkg = when {
            rootPkg != null && !isNoApp(rootPkg) -> rootPkg
            else -> currentPkg
        }
        if (appPkg.isEmpty() || isExcluded(appPkg) || isHomeOrSystem(appPkg) || isNoApp(appPkg)) {
            return Decision.NothingToScan
        }
        val rootMatchesApp = rootPkg == appPkg
        val candidateWindowId = when {
            rootMatchesApp && rootWindowId != NO_WINDOW_ID -> rootWindowId
            appPkg == currentPkg -> lastAppWindowId
            else -> NO_WINDOW_ID
        }
        if (candidateWindowId != NO_WINDOW_ID && nowMs >= windowFallbackBlockedUntilMs) {
            return Decision.CaptureWindow(
                appPkg = appPkg,
                windowId = candidateWindowId,
                useRootBounds = rootMatchesApp && rootWindowId == candidateWindowId,
                allowDisplayOnFailure = rootMatchesApp,
            )
        }
        // Only fall back to full-display capture when rootInActiveWindow actively confirms the allowed app is in front.
        return if (rootMatchesApp) Decision.CaptureDisplay(appPkg) else Decision.NothingToScan
    }
}
