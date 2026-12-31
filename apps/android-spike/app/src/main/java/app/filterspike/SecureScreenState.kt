package app.filterspike

/**
 * Pure state machine for protected (`FLAG_SECURE`) screens:
 * - Splash grace period ([GRACE_MS]): waits before raising the full-screen question so transient `FLAG_SECURE` splashes
 *   (e.g. TikTok startup) never prompt on launch.
 * - Two-capture confirmation ([CLEAR_STREAK]): requires two consecutive successful window captures of the same kind (or
 *   switching to another screen kind) before clearing a protected state, so a single intermediate chat-list capture
 *   between WhatsApp's avatar popup and its full-screen photo viewer never forgets the user's answer.
 * - Back-loop guard ([LEAVE_AGAIN_MS]): when a remembered "back" (`answer == false`) fires and the previous screen is
 *   also protected of the same kind, shows the question without firing `GLOBAL_ACTION_BACK` repeatedly in an infinite loop.
 */
class SecureScreenState(
    private val graceMs: Long = GRACE_MS,
    private val leaveAgainMs: Long = LEAVE_AGAIN_MS,
) {
    var shownKind: String? = null
        private set
    var okStreak: Int = 0
        private set
    var seenKind: String? = null
        private set
    var seenAt: Long = 0L
        private set
    var leftKind: String? = null
        private set
    var leftAt: Long = 0L
        private set

    sealed class Action {
        /** Home/SystemUI or an app where photos are unlikely: do not ask. */
        data class Ignore(val clearCovers: Boolean) : Action()
        /** Already showing or already approved for this visit. */
        data object AlreadyHandled : Action()
        /** Still inside the splash grace period; re-check after [delayMs]. */
        data class WaitGrace(val delayMs: Long) : Action()
        /** Remembered "show" answer: let the user see this kind for this visit. */
        data object AllowRemembered : Action()
        /** Show the full-screen question; if [autoBack] is true, also navigate back once. */
        data class Ask(val autoBack: Boolean) : Action()
    }

    enum class ClearStep { NONE, RESCAN_TO_CONFIRM, CLEARED }

    fun onRefused(
        kind: String,
        nowMs: Long,
        gateKey: String?,
        isHomeOrSystem: Boolean,
        mayShowSecure: Boolean,
        rememberedAnswer: Boolean?,
    ): Action {
        okStreak = 0
        if (isHomeOrSystem) return Action.Ignore(clearCovers = false)
        if (!mayShowSecure) return Action.Ignore(clearCovers = true)
        if (shownKind == kind || gateKey == kind) return Action.AlreadyHandled
        if (seenKind != kind) {
            seenKind = kind
            seenAt = nowMs
        }
        val left = graceMs - (nowMs - seenAt)
        if (left > 0) return Action.WaitGrace(left + 50L)
        return when (rememberedAnswer) {
            true -> {
                shownKind = kind
                Action.AllowRemembered
            }
            false -> {
                val shouldBack = leftKind != kind || nowMs - leftAt > leaveAgainMs
                if (shouldBack) {
                    leftKind = kind
                    leftAt = nowMs
                }
                Action.Ask(autoBack = shouldBack)
            }
            null -> Action.Ask(autoBack = false)
        }
    }

    fun onUserAnswer(kind: String, show: Boolean, nowMs: Long) {
        if (show) {
            shownKind = kind
        } else {
            leftKind = kind
            leftAt = nowMs
        }
    }

    /** Called when a window capture succeeds. */
    fun onWindowCaptureSucceeded(currentKind: String, gateKey: String?, gateShown: Boolean): ClearStep {
        seenKind = null
        okStreak++
        val openKind = gateKey ?: shownKind ?: return ClearStep.NONE
        return if (okStreak >= CLEAR_STREAK || currentKind != openKind) {
            shownKind = null
            ClearStep.CLEARED
        } else if (gateShown) {
            ClearStep.RESCAN_TO_CONFIRM
        } else {
            ClearStep.NONE
        }
    }

    fun onDisplayCaptureSucceeded() {
        seenKind = null
    }

    fun onDisplayWindowChanged(newKind: String, gateKey: String?): Boolean {
        if (shownKind != null && newKind != shownKind) shownKind = null
        return gateKey != null && newKind != gateKey
    }

    fun onScreenOff(gateWasShown: Boolean) {
        if (!gateWasShown) seenKind = null
    }

    fun onAppChanged() {
        shownKind = null
        seenKind = null
        okStreak = 0
    }

    companion object {
        const val GRACE_MS = 1500L
        const val LEAVE_AGAIN_MS = 3000L
        const val CLEAR_STREAK = 2
    }
}
