package app.filterspike

import kotlin.math.exp

/**
 * The scroll offsets that covers are drawn with, frame by frame (27 Dec 2026). Two of them: [top] for the upper edges and [bottom] for the lower ones,
 * because a cover must hide its photo even when [ScrollPath] guessed wrong. Whatever must grow grows at once; whatever is too much goes back softly ([EASE_MS]),
 * so a correction never shows as a jump and never uncovers anything.
 *
 * Pure (no android.*) so it runs in JVM unit tests. Main thread only. Times as in [ScrollPath].
 */
class CoverGlide(private val path: ScrollPath) {
    /** The content's own offset (the middle of the two). */
    var middle = 0f; private set
    var top = 0f; private set
    var bottom = 0f; private set
    private var lastAt = Double.NaN

    /** Covers appear on an empty screen: no frame came before this one. */
    fun start(now: Double) { lastAt = Double.NaN; frame(now) }

    /** Moves on to the frame at [now]. False when the edges stand on their photos and nothing is left to do. */
    fun frame(now: Double): Boolean {
        val here = path.offset(now + path.lead, now)
        val slack = path.slack(now)
        val up = if (slack.sign > 0) slack.on else slack.back        // content moves up: the upper edge leads
        val down = if (slack.sign > 0) slack.back else slack.on
        var over = up; var under = down
        if (!lastAt.isNaN()) {
            // What an event said since the last frame changed the past too: the edges stay where they were drawn and go on from there.
            val was = path.offset(lastAt + path.lead, now)
            val fade = exp(-(now - lastAt).coerceIn(0.0, 100.0) / EASE_MS).toFloat()
            val o = top - was; val u = was - bottom
            over = if (o > up) up + (o - up) * fade else up
            under = if (u > down) down + (u - down) * fade else down
        }
        lastAt = now
        middle = here
        if (!path.moving(now) && over < DONE_PX && under < DONE_PX) {
            top = here; bottom = here
            return false
        }
        top = here + over; bottom = here - under
        return true
    }

    companion object {
        /** An edge that is too far out comes back by 63% in this time. */
        const val EASE_MS = 80.0
        private const val DONE_PX = 0.5f
    }
}
