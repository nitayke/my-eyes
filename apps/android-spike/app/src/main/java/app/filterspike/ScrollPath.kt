package app.filterspike

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Where the app's content is between two scroll events (27 Dec 2026).
 *
 * Android tells about a scroll only every 100 ms plus a frame (`View` collects the distance and sends it once), so covers that move with the
 * events alone take ~9 steps a second and trail their photos by up to 100 ms of motion. Each event does say exactly where the content was when it
 * was sent, and a fling slows down evenly, so the way until the next event can be foretold: on the recorded gestures of the phone the mean error
 * falls from 44 to 9 px (`ScrollReplayTest`). The same samples say where the content was a moment ago, when a screenshot was taken.
 *
 * What is certain: an event is sent at most 100 ms after the first motion that the last one did not count, so when none has come for [STOPPED_MS] the content
 * stands exactly where the last event left it.
 *
 * Pure (no android.*) so it runs in JVM unit tests. Main thread only. Times: ms of [android.os.SystemClock.uptimeMillis], the clock of the display's frames too.
 */
class ScrollPath {
    private val at = DoubleArray(SIZE)
    private val y = FloatArray(SIZE)
    /** Samples so far; sample i lives at i % SIZE. */
    private var n = 0
    /** Standing offset before any samples after a reset. */
    private var base = 0f
    /** When the finger came down on moving content. That stops a fling at once; what follows is a new motion, or none. */
    private var heldAt = Double.NEGATIVE_INFINITY

    /** `exp.txt` `glide=0`: stand where the last event was, as before 27 Dec 2026. */
    var foretell = true
    /** What is drawn now is seen this much later, ms, less what the app's events are ahead of its own picture: covers are drawn for that moment. */
    var lead = 0.0

    private fun t(i: Int) = at[i % SIZE]
    private fun p(i: Int) = y[i % SIZE]
    private val oldest get() = max(0, n - SIZE)

    /** The content went on by [move] px to [offset]; an event sent at [sentAt] says so. */
    fun moved(offset: Float, move: Float, sentAt: Double) {
        if (n == 0) push(sentAt - STEP_MS, offset - move)
        // Two reports of one moment (or one that overtook another): one sample.
        if (sentAt < t(n - 1) + SAME_MS) { y[(n - 1) % SIZE] = offset; return }
        push(sentAt, offset)
    }

    private fun push(time: Double, offset: Float) { at[n % SIZE] = time; y[n % SIZE] = offset; n++ }

    /** The finger came down on the screen at [time]. */
    fun held(time: Double) { if (moving(time)) heldAt = time }

    /** Drops all remembered motion history (app switch / screen off) while keeping the cumulative [offset] origin. */
    fun reset(offset: Float = 0f) {
        base = offset
        n = 0
        heldAt = Double.NEGATIVE_INFINITY
    }

    /** Nothing is known to have stopped yet: covers need a frame loop. */
    fun moving(now: Double): Boolean = n > 0 && now - t(n - 1) < SURE_MS

    /** The content's offset at [time], as far as the events that came until [now] tell. */
    fun offset(time: Double, now: Double = time): Float {
        if (n == 0) return base
        val last = n - 1
        if (time >= t(last)) return p(last) + if (now - t(last) >= SURE_MS) 0f else ahead(time)
        var i = last
        while (i - 1 > oldest && t(i - 1) > time) i--
        if (t(i - 1) > time) return p(i - 1)          // longer ago than we remember
        val from = max(t(i - 1), t(i) - STEP_MS)      // a pause before it: the motion began a step before the event
        if (time <= from) return p(i - 1)
        // A cubic between the two samples with the speeds of both sides, so that a slowing fling is not cut short.
        val h = t(i) - from
        val v = (p(i) - p(i - 1)) / h
        val v0 = if (from > t(i - 1) + 1 || i - 1 <= oldest) v else between(speed(i - 1), v)
        val v1 = if (i == last) v else between(v, speed(i + 1))
        val u = (time - from) / h
        val u2 = u * u; val u3 = u2 * u
        return (p(i - 1) * (2 * u3 - 3 * u2 + 1) + h * v0 * (u3 - 2 * u2 + u) + p(i) * (3 * u2 - 2 * u3) + h * v1 * (u3 - u2)).toFloat()
    }

    /** The slope where two pieces of the way meet: never beyond the slower one's reach, so the curve does not swing over. */
    private fun between(a: Double, b: Double) = if (a * b <= 0) 0.0 else 2 * a * b / (a + b)

    /** The way since the last event at [time], foretold. */
    private fun ahead(time: Double): Float {
        if (!foretell) return 0f
        val last = n - 1
        var s = min(time - t(last), CAP_MS + lead)
        if (heldAt > t(last) - STEP_MS) s = min(s, heldAt - t(last))
        if (s <= 0) return 0f
        val v = speed(last)
        // Fitted on the recorded gestures and on made-up drags and flicks: the speed goes on changing for a while the way it just did, and fades a little.
        val d = if (fresh(last)) v * FIRST else v * (KEEP - FADE * s) + (v - speed(base(last))) * TREND
        return (s * if (v >= 0) d.coerceIn(0.0, v * MOST) else d.coerceIn(v * MOST, 0.0)).toFloat()
    }

    /** When the last event was sent. */
    val lastAt get() = if (n == 0) 0.0 else t(n - 1)

    /** The speed at [time], px/ms, as [offset] has it. */
    fun speedAt(time: Double, now: Double): Float = (offset(time + 10, now) - offset(time - 10, now)) / 20

    /** How far off [offset] at [time] may be when the moment itself is only known to a few ms, as for the frame of a screenshot; 0 when the content stood still. */
    fun wobble(time: Double, now: Double): Float = abs(offset(time + MOMENT_MS, now) - offset(time - MOMENT_MS, now))

    /** How far the foretold place may be ahead of the truth ([Slack.back]) or behind it ([Slack.on]) at [now], px >= 0 along the motion. */
    fun slack(now: Double): Slack {
        if (n == 0) return Slack.NONE
        val last = n - 1
        val s = now - t(last)
        if (s >= SURE_MS) return Slack.NONE
        val v = abs(speed(last))
        val gone = abs(ahead(now)).toDouble()
        val since = min(s, CAP_MS)
        val on = when {
            // The finger stopped it, and may be pushing on by now, as it did before.
            heldAt > t(last) - STEP_MS -> v * ON * max(0.0, heldAt - t(last)) + quickest(last) * ON_HELD * min(CAP_MS, max(0.0, now - max(heldAt + LIFT_MS, t(last))))
            fresh(last) -> v * since * ON_FIRST
            else -> v * since * ON
        }
        val back = if (s >= STOPPED_MS) gone else gone * BACK           // no event when one was due: it probably stands at the last one
        return Slack(on.toFloat(), back.toFloat(), if (speed(last) >= 0) 1 else -1)
    }

    class Slack(val on: Float, val back: Float, val sign: Int) { companion object { val NONE = Slack(0f, 0f, 1) } }

    /** The sample that event [i]'s speed is measured from: the one before it, or an earlier one when events come close together. */
    private fun base(i: Int): Int {
        var j = i - 1
        while (j > oldest && t(i) - t(j) < MIN_SPAN_MS) j--
        return j
    }

    /** Length of the motion since [base], ms: a pause before it does not count. */
    private fun span(i: Int): Double { val j = base(i); return max(MIN_SPAN_MS, t(i) - max(t(j), t(j + 1) - STEP_MS)) }

    /** Mean speed over that motion, px/ms. */
    private fun speed(i: Int): Double = (p(i) - p(base(i))) / span(i)

    /** The highest speed in the last seconds: how hard this hand flicks. */
    private fun quickest(last: Int): Double {
        var i = last; var v = 0.0
        while (i > oldest && t(last) - t(i) < RECENT_MS) v = max(v, abs(speed(i--)))
        return v
    }

    /** Event [i] is the first of its gesture: it says nothing about how the speed changes. */
    private fun fresh(i: Int): Boolean { val j = base(i); return j <= oldest || t(j + 1) - t(j) > NEXT_MS }

    companion object {
        private const val SIZE = 48
        /** From the motion that starts a report until the report: 100 ms and a frame. */
        const val STEP_MS = 113.0
        private const val SAME_MS = 4.0
        private const val MIN_SPAN_MS = 60.0
        /** Events farther apart belong to two motions. */
        const val NEXT_MS = 180.0
        /** An event is due: from here on the far edge of a cover goes back to where the last event was. */
        const val STOPPED_MS = 135.0
        /** ... and by now it is sure: 1.1% of the events in a scroll came later (phone logs). */
        const val SURE_MS = 160.0
        /** The moment of a screenshot's frame, give or take. */
        private const val MOMENT_MS = 12.0
        /** From the finger on the glass to the first motion under it. */
        private const val LIFT_MS = 30.0
        private const val RECENT_MS = 1500.0
        /** Never foretell farther than an event can be away. */
        private const val CAP_MS = 118.0

        // The way until the next event, from the last two speeds (see [ahead]).
        private const val KEEP = 0.86
        private const val FADE = 0.0011
        private const val TREND = 0.237
        private const val MOST = 1.25
        private const val FIRST = 1.05

        // Room for a wrong guess, as a share of the way since the last event. Chosen on the replay so that no kind of gesture shows more of a photo than before.
        /** The content is farther than foretold. */
        private const val ON = 0.15
        /** ... after the first event of a gesture. */
        private const val ON_FIRST = 0.4
        /** ... and after a finger stopped it. */
        private const val ON_HELD = 0.35
        /** The content is not that far yet. */
        private const val BACK = 0.25
    }
}
