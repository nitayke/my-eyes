package app.filterspike

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max

/**
 * When to take the next picture while the content scrolls (1 Jan 2027). The first scroll event of a gesture comes when hardly anything new is in sight, and a picture taken then is wasted: Android
 * refuses the next one for a third of a second, just while the new photo comes in. So a picture waits until [need] px that the last one did not have are in sight, and then goes out at once, not
 * only with the next scroll event (they come every ~100 ms). Pure.
 */
object ScrollLook {
    /** No scroll event for this long: another one is due, and tells better. */
    const val FORETOLD_MS = 120L

    /**
     * Milliseconds until the next picture, or null: the next scroll event tells. [moved]: px since the last picture, either way; [speed]: px/ms; [gap]: ms until Android takes another one.
     */
    fun wait(moved: Float, need: Float, speed: Float, gap: Long): Long? {
        val left = need - abs(moved)
        if (left <= 0) return gap
        if (speed == 0f) return null
        val late = ceil(left / abs(speed)).toLong()
        return if (late > FORETOLD_MS) null else max(gap, late)
    }
}
