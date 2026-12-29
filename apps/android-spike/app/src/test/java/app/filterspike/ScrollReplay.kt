package app.filterspike

import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * A phone on paper for [ScrollReplayTest]: a feed of photos scrolls by, Android reports the scroll as it really does (every 100 ms and a frame, late now and then), scans of
 * the moving screen come back a quarter of a second later, and two ways of moving the covers are drawn over the same frames: [Before] (up to 26 Dec 2026) and [After].
 *
 * The motions: gestures recorded on the phone (src/test/resources/scroll_gestures.txt, numbers only), and made-up ones like a hand makes them, with the flings of HyperOS (the speed
 * falls evenly, 463 ms) and of plain Android (OverScroller's spline). Times in ms, distances in px of a 1080 x 2460 screen.
 */
internal object ScrollReplay {
    const val W = 1080
    /** The visible content, between the status bar and the navigation bar. */
    const val AREA_TOP = 104
    const val AREA_BOTTOM = 2392
    /** The frame of a scan shows the content of about this long before the capture was asked for (phone logs: 15 ms, 10-90%: -5..37). */
    const val FRAME_LAG = 15.0

    /** One way the content moved: [y] over time, still outside 0..[end]. [touches]: when the finger came down. */
    class Motion(val name: String, val end: Double, val touches: List<Double>, private val y: (Double) -> Double) {
        fun at(t: Double): Int = y(t.coerceIn(0.0, end)).roundToInt()
    }

    class Photo(val top: Int, val bottom: Int)

    // ---- motions --------------------------------------------------------------------------

    /** The recorded events are where the content was at those moments; between them a smooth curve. */
    fun recorded(line: String): Motion {
        val f = line.trim().split(' ')
        val ts = ArrayList<Double>(); val ys = ArrayList<Double>()
        ts += 0.0; ys += 0.0
        var t = ScrollPath.STEP_MS; var y = 0.0
        for ((i, e) in f.drop(1).withIndex()) {
            val (dt, dy) = e.split(',').map { it.toDouble() }
            if (i > 0) t += max(dt, 8.0)
            y += dy; ts += t; ys += y
        }
        return Motion(f[0], t, listOf(-40.0), spline(ts.toDoubleArray(), ys.toDoubleArray()))
    }

    /** Monotone cubic through the points (Fritsch-Carlson, as scipy's PCHIP). */
    private fun spline(x: DoubleArray, y: DoubleArray): (Double) -> Double {
        val n = x.size
        val h = DoubleArray(n - 1) { x[it + 1] - x[it] }
        val d = DoubleArray(n - 1) { (y[it + 1] - y[it]) / h[it] }
        val m = DoubleArray(n)
        for (i in 1 until n - 1) if (d[i - 1] * d[i] > 0) {
            val w1 = 2 * h[i] + h[i - 1]; val w2 = h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
        }
        m[0] = d[0]; m[n - 1] = d[n - 2]
        return { t ->
            var i = 0
            while (i < n - 2 && x[i + 1] < t) i++
            val u = ((t - x[i]) / h[i]).coerceIn(0.0, 1.0); val u2 = u * u; val u3 = u2 * u
            y[i] * (2 * u3 - 3 * u2 + 1) + h[i] * m[i] * (u3 - 2 * u2 + u) + y[i + 1] * (3 * u2 - 2 * u3) + h[i] * m[i + 1] * (u3 - u2)
        }
    }

    /** Pieces of motion one after the other; each is (length, distance as a function of its own time). */
    private class Path {
        val parts = ArrayList<Triple<Double, Double, (Double) -> Double>>()   // start, length, distance
        val touches = ArrayList<Double>()
        var t = 0.0
        fun add(len: Double, d: (Double) -> Double) { parts += Triple(t, len, d); t += len }
        fun hold(len: Double) = add(len) { 0.0 }
        fun touch() { touches += t }
        fun motion(name: String) = Motion(name, t, touches) { at ->
            var y = 0.0
            for ((s, len, d) in parts) { if (at <= s) break; y += d(min(at - s, len)) }
            y
        }
    }

    /** A finger that drags [d] px in [len] ms and stops by itself (minimum jerk). */
    private fun Path.drag(d: Double, len: Double) { touch(); add(len) { t -> val u = t / len; d * u * u * u * (10 - 15 * u + 6 * u * u) } }

    /** The finger's part of a flick: up to [v] px/ms in [ramp] ms, then on at that speed until it lifts. */
    private fun Path.finger(v: Double, ramp: Double, len: Double) {
        touch()
        add(len) { t -> if (t < ramp) v * (t / 2 - ramp / (2 * PI) * sin(PI * t / ramp)) else v * (ramp / 2 + (t - ramp)) }
    }

    /** HyperOS: the speed falls to 78% in every 113 ms. */
    private fun Path.hyperFling(v: Double, cut: Double = 1e9) {
        val tau = 463.0
        add(min(cut, tau * ln(max(1.01, abs(v) / 0.03)))) { t -> v * tau * (1 - exp(-t / tau)) }
    }

    /** Plain Android's OverScroller for 440 dpi. */
    private fun Path.splineFling(v: Double, cut: Double = 1e9) {
        val coef = 9.80665f * 39.37f * 440f * 0.84f; val fr = 0.015; val dec = ln(0.78) / ln(0.9)
        val l = ln(0.35 * abs(v) * 1000 / (fr * coef))
        val len = 1000 * exp(l / (dec - 1)); val dist = fr * coef * exp(dec / (dec - 1) * l) * if (v < 0) -1 else 1
        add(min(cut, len)) { t -> dist * splinePosition(t / len) }
    }

    private fun splinePosition(a: Double): Double {
        val p1 = 0.5 * 0.35; val p2 = 1 - 1.0 * (1 - 0.35)
        var lo = 0.0; var hi = 1.0
        repeat(30) {
            val x = (lo + hi) / 2
            if (3 * x * (1 - x) * ((1 - x) * p1 + x * p2) + x * x * x > a) hi = x else lo = x
        }
        val x = (lo + hi) / 2
        return 3 * x * (1 - x) * ((1 - x) * 0.5 + x) + x * x * x
    }

    private fun Random.of(a: Double, b: Double) = a + (b - a) * nextDouble()

    /** Made-up gestures, [n] of each kind. */
    fun handMade(n: Int, seed: Long = 5): List<Motion> {
        val r = Random(seed)
        val out = ArrayList<Motion>()
        repeat(n) {
            out += Path().apply { repeat(4) { drag(r.of(250.0, 800.0), r.of(450.0, 900.0)); hold(r.of(150.0, 500.0)) } }.motion("slow reading")
            out += Path().apply { val v = r.of(2.0, 8.0); finger(v, r.of(40.0, 80.0), r.of(90.0, 170.0)); hyperFling(v) }.motion("flick, HyperOS")
            out += Path().apply { val v = r.of(2.0, 8.0); finger(v, r.of(40.0, 80.0), r.of(90.0, 170.0)); splineFling(v) }.motion("flick, plain Android")
            out += Path().apply {
                val v = r.of(2.0, 7.0); finger(v, r.of(40.0, 80.0), r.of(90.0, 170.0)); hyperFling(v, r.of(150.0, 700.0)); touch(); hold(400.0)
            }.motion("fling stopped by a touch")
            out += Path().apply {
                repeat(4) { val v = r.of(2.5, 7.0); finger(v, r.of(40.0, 80.0), r.of(90.0, 170.0)); hyperFling(v, r.of(250.0, 600.0)); touch(); hold(r.of(15.0, 60.0)) }
            }.motion("flick after flick")
            out += Path().apply {
                repeat(2) { drag(r.of(400.0, 900.0), r.of(300.0, 500.0)); touches.removeAt(touches.size - 1); drag(-r.of(300.0, 700.0), r.of(300.0, 500.0)); touches.removeAt(touches.size - 1) }
                touches += 0.0; hold(200.0)
            }.motion("back and forth")
            out += Path().apply {
                repeat(3) {
                    val v = r.of(1.0, 3.0); finger(v, 60.0, r.of(200.0, 400.0))
                    val b = r.of(30.0, 60.0); add(b) { t -> v * (t - t * t / (2 * b)) }; hold(r.of(250.0, 500.0))
                }
            }.motion("finger stops dead")
        }
        return out
    }

    /** One photo a page: every swipe goes on by one page and settles there, now and then one back. */
    fun pages(n: Int, seed: Long = 9): List<Motion> {
        val r = Random(seed)
        return List(n) { i -> Path().apply { repeat(5) { k -> drag(if (k == 3) -W.toDouble() else W.toDouble(), r.of(260.0, 520.0)); hold(if (i % 2 == 0) r.of(500.0, 1200.0) else r.of(60.0, 300.0)) } }
            .motion(if (i % 2 == 0) "page by page" else "page by page, in a hurry") }
    }

    // ---- the phone -------------------------------------------------------------------------

    /** What the service gets to know, and when. */
    class Tape(val motion: Motion, val frameMs: Double, val photos: List<Photo>, val events: List<Event>, val scans: List<Scan>, val frames: IntArray, val top: Int, val bottom: Int)
    /** [sent] by the app, [came] to the service. */
    class Event(val sent: Double, val came: Double, val move: Int)
    /** [asked]: the capture was asked for; [caught]: its callback ran; [done]: the covers are ready. Boxes are on the screen of the frame. */
    class Scan(val asked: Double, val caught: Double, val done: Double, val boxes: List<Box>)
    class Box(val top: Int, val bottom: Int, val openTop: Boolean, val openBottom: Boolean, val photo: Int, val whole: Boolean)

    fun feed(r: Random): List<Photo> {
        val out = ArrayList<Photo>()
        var y = -6000 + r.nextInt(900)
        while (y < 24000) {
            val h = (W * doubleArrayOf(1.25, 1.25, 1.0, 1.0, 0.75, 0.5625, 1.333)[r.nextInt(7)]).toInt()
            out += Photo(y, y + h)
            y += h + 180 + r.nextInt(320)
        }
        return out
    }

    /** [bars]: the app has a bar of its own above and below the feed, and the service does not know what cuts the photos there. */
    fun tape(m: Motion, hz: Int, seed: Long, bars: Boolean = false): Tape = tape(m, hz, seed, bars, AREA_TOP + if (bars) 200 else 0, AREA_BOTTOM - if (bars) 150 else 0, ::feed)

    /** A row that scrolls sideways: "top" and "bottom" are left and right here. [whole]: a pager, each photo as wide as the screen. */
    fun sideTape(m: Motion, hz: Int, seed: Long, whole: Boolean) = tape(m, hz, seed, false, 0, W, { r -> row(r, whole) }, least = 128)

    private fun row(r: Random, whole: Boolean): List<Photo> {
        val out = ArrayList<Photo>()
        val w = if (whole) W else 380 + r.nextInt(300); val gap = if (whole) 0 else 24 + r.nextInt(24)
        var x = -20 * (w + gap) + if (whole) 0 else 40
        while (x < 24000) { out += Photo(x, x + w); x += w + gap }
        return out
    }

    private fun tape(m: Motion, hz: Int, seed: Long, bars: Boolean, top: Int, bottom: Int, page: (Random) -> List<Photo>, least: Int = 200): Tape {
        val r = Random(seed)
        val dt = 1000.0 / hz
        val photos = page(r)
        val n = ((m.end + 900) / dt).toInt()
        val frames = IntArray(n) { m.at(it * dt) }
        val events = ArrayList<Event>()
        var due = Double.NaN; var sum = 0; var last = -1.0
        for (k in 0 until n) {
            val t = k * dt
            if (!due.isNaN() && due <= t) {
                // On its way: a few ms, now and then a busy moment.
                val came = max(last + 0.1, due + 2 + -ln(1 - r.nextDouble()) * 4 + if (r.nextInt(30) == 0) r.nextDouble() * 40 else 0.0)
                events += Event(due, came, sum); last = came
                due = Double.NaN; sum = 0
            }
            val d = if (k == 0) 0 else frames[k] - frames[k - 1]
            if (d != 0) { sum += d; if (due.isNaN()) due = t + 100 + r.nextDouble() * 3 }
        }
        // Scans: while the content moves at most every 350 ms, asked for when an event comes; and one when it is quiet for 140 ms.
        val scans = ArrayList<Scan>()
        var lastAsk = -1000.0; var busyUntil = -1.0
        fun scan(at: Double) {
            val caught = at + 40 + r.nextDouble() * 45
            val done = caught + 110 + r.nextDouble() * 130
            val seen = m.at(at - FRAME_LAG + (r.nextGaussian() * 8))
            val boxes = photos.mapIndexedNotNull { i, p ->
                val t = max(p.top - seen, top); val b = min(p.bottom - seen, bottom)
                if (b - t < least) return@mapIndexedNotNull null
                fun off() = if (r.nextInt(10) < 6) 0 else r.nextInt(9) - 4      // the finder's noise
                Box(if (t == top) t else t + off(), if (b == bottom) b else b + off(), t == top && !bars, b == bottom && !bars, i, t > top && b < bottom)
            }
            scans += Scan(at, caught, done, boxes); lastAsk = at; busyUntil = done
        }
        for ((i, e) in events.withIndex()) {
            if (e.came >= busyUntil && e.came - lastAsk >= 350) scan(e.came)
            val next = events.getOrNull(i + 1)?.came ?: 1e9
            if (next - e.came > 140) scan(max(e.came + 140, max(busyUntil, lastAsk + 340)))
        }
        return Tape(m, dt, photos, events, scans, frames, top, bottom)
    }

    /** One cover on one frame: which photo it is for, and its edges on the screen. */
    class Drawn(val photo: Int, val top: Float, val bottom: Float)

    interface Way { fun event(e: Event) {}; fun scan(s: Scan) {}; fun caught(s: Scan) {}; fun touch(t: Double) {}; fun frame(t: Double): List<Drawn> }

    /** Covers as they moved until 26 Dec 2026: with the events, stretched by speed x 120 ms on the side the content goes to, scans put in place of the old boxes. */
    class Before(first: List<Box>) : Way {
        private var y = 0f; private var v = 0f; private var lead = 0f; private var last = 0.0
        private var anchor = 0f; private var boxes = first
        private val anchors = HashMap<Scan, Float>()
        override fun event(e: Event) {
            val now = e.came
            val dt = (now - last).coerceIn(8.0, 200.0)
            val nv = (e.move * 1000 / dt).toFloat()
            v = if (now - last > 150) nv else v * 0.5f + nv * 0.5f
            last = now; y += e.move
            lead = min(abs(v) * 0.12f, 330f) * if (v > 0) 1 else -1
        }
        override fun caught(s: Scan) { anchors[s] = y }
        override fun scan(s: Scan) { boxes = s.boxes; anchor = anchors.getValue(s) }
        override fun frame(t: Double): List<Drawn> {
            if (t - last >= 160) { v = 0f; lead = 0f }
            return boxes.map { Drawn(it.photo, it.top + anchor - y - max(lead, 0f), it.bottom + anchor - y - min(lead, 0f)) }
        }
    }

    /** Covers as they move now. [bars]: the phone's bars, as the scans see them. */
    class After(first: List<Box>, private val bars: ScreenBars.Seen? = null) : Way {
        private val path = ScrollPath()
        private val glide = CoverGlide(path)
        val board = CoverBoard<Box>()
        private var y = 0f
        private var alive = true
        init { board.put(first.map(::ask), 0f, 0f, 0.0, soft = false); glide.start(0.0) }
        private fun ask(b: Box) = CoverBoard.Ask(b, intArrayOf(0, b.top, W, b.bottom), b.openTop, b.openBottom)
        override fun event(e: Event) { y += e.move; path.moved(y, e.move.toFloat(), e.sent); alive = true }
        override fun touch(t: Double) { path.held(t) }
        override fun scan(s: Scan) {
            val at = s.asked - FRAME_LAG
            board.put(s.boxes.map(::ask), path.offset(at, s.done), path.wobble(at, s.done), s.done, soft = true, melt = true, bars = bars)
            alive = true
        }
        override fun frame(t: Double): List<Drawn> {
            if (alive) { val a = glide.frame(t); val b = board.frame(t, glide); alive = a || b }
            // What a bar hides of a cover it hides of the photo too, so it counts as covered.
            return board.pieces.filter { !it.leaving }.map { Drawn(it.cover.photo, it.top, it.bottom) }
        }
    }

    /** Covers of a row as they were until 28 Dec 2026: they stood until the next scan. */
    class SideBefore(first: List<Box>) : Way {
        private var boxes = first
        override fun scan(s: Scan) { boxes = s.boxes }
        override fun frame(t: Double) = boxes.map { Drawn(it.photo, it.top.toFloat(), it.bottom.toFloat()) }
    }

    /** ... and as they go along now. The row's bounds are known [ASK] ms after the first event of a gesture. */
    class SideAfter(first: List<Box>) : Way {
        private val side = SideScroll()
        private val still = CoverGlide(ScrollPath())
        private val glide = CoverGlide(side.path)
        val board = CoverBoard<Box>()
        private var known = Double.NaN
        init { put(first, 0f, 0f, 0.0, false); still.start(0.0) }
        private fun put(b: List<Box>, x: Float, wobble: Float, now: Double, soft: Boolean) =
            board.put(b.map { CoverBoard.Ask(it, intArrayOf(it.top, 500, it.bottom, 1100)) }, 0f, 0f, now, soft, x = x, wobbleX = wobble)
        override fun event(e: Event) {
            if (e.move != 0 && side.moved("row", e.move, e.sent) == SideScroll.Heard.NEW) { board.slide(null, side.before); known = e.came + ASK }
        }
        override fun touch(t: Double) { side.path.held(t) }
        override fun scan(s: Scan) { val at = s.asked - FRAME_LAG; put(s.boxes, side.path.offset(at, s.done), side.path.wobble(at, s.done), s.done, true) }
        override fun frame(t: Double): List<Drawn> {
            if (t >= known) { known = Double.NaN; if (board.slide(CoverBoard.Row(0, 480f, W, 1120f), side.before)) glide.start(t) else side.nothingThere() }
            if (board.slides) glide.frame(t)
            board.frame(t, still, if (board.slides) glide else null)
            return board.pieces.filter { !it.leaving && it.right > it.left }.map { Drawn(it.cover.photo, it.left, it.right) }
        }
        private companion object { const val ASK = 12.0 }
    }

    /**
     * A scroll of Chrome, as in the logs of 29 Dec 2026: the distances of [t], and the page's position at once when it sets off and then every 95 to 160 ms, each telling a place
     * that the screen shows only later (distances ~52 ms, positions ~28 ms).
     * A page event's move is where the page is.
     */
    fun webEvents(t: Tape, seed: Long): Pair<Tape, List<Event>> {
        val r = Random(seed)
        var told = 0
        val dist = ArrayList<Event>()
        for (e in t.events) { val at = t.motion.at(e.sent + 52 + r.nextGaussian() * 12); if (at != told) dist += Event(e.sent, e.came + 30, at - told); told = at }
        val end = t.motion.at(t.motion.end); val last = t.events.lastOrNull()
        if (last != null && told != end) dist += Event(last.sent + 100, max(last.sent + 132, last.came + 31), end - told)
        val pages = ArrayList<Event>()
        var at = 0.0; var pos = 0; var next = 0.0
        while (at < t.motion.end + 200) {
            val p = t.motion.at(at + 28 + r.nextGaussian() * 25)
            // The last word is missing now and then: the distances tell the last few px alone.
            if (p != pos && at >= next && !(at > t.motion.end && r.nextInt(3) > 0)) { pages += Event(at, at + 25 + r.nextDouble() * 20, p); pos = p; next = at + 95 + r.nextDouble() * 65 }
            at += t.frameMs
        }
        return Tape(t.motion, t.frameMs, t.photos, dist, t.scans, t.frames, t.top, t.bottom) to pages
    }

    /** The covers of a page in Chrome. [positions]: the page's position is used too; [lag]: ms that its events are taken to be late. One scroll came before, so it is known where the page is. */
    class Web(first: List<Box>, private val pages: List<Event>, positions: Int, lag: Long, lead: Int = 0, private val frameLag: Int = 0, private val drawMs: Double = 40.0) : Way {
        private val tracker = ScrollTracker().apply { this.positions = positions; webLagMs = lag; webLead = lead.toDouble() }
        private val shown = ArrayDeque<Pair<Double, List<Drawn>>>()
        private val glide = CoverGlide(tracker.path)
        private val board = CoverBoard<Box>()
        private var next = 0
        init {
            page(500, -8000.0, -8000.0); dist(600, -7900.0, -7900.0); page(1100, -7890.0, -7890.0)
            board.put(first.map(::ask), tracker.y, 0f, 0.0 + T0, soft = false); glide.start(0.0 + T0)
        }
        private fun ask(b: Box) = CoverBoard.Ask(b, intArrayOf(0, b.top, W, b.bottom), b.openTop, b.openBottom)
        // Times from 10 s on: the tracker takes whole ms, and 0 for "never".
        private fun page(pos: Int, sent: Double, came: Double) = tracker.onScrollEvent(5, "android.webkit.WebView", -1, -1, pos, 90000, 0, now = came.toLong() + T0, sentAt = sent.toLong() + T0)
        private fun dist(dy: Int, sent: Double, came: Double) = tracker.onScrollEvent(5, "android.widget.FrameLayout", 0, dy, 0, 0, 0, now = came.toLong() + T0, sentAt = sent.toLong() + T0)
        private fun pagesUntil(t: Double) { while (next < pages.size && pages[next].came <= t) pages[next++].let { page(it.move + 1100, it.sent, it.came) } }
        override fun event(e: Event) { pagesUntil(e.came); dist(e.move, e.sent, e.came) }
        override fun touch(t: Double) { tracker.path.held(t + T0) }
        override fun scan(s: Scan) {
            pagesUntil(s.done)
            val at = s.asked - FRAME_LAG - frameLag + T0; val now = s.done + T0
            board.put(s.boxes.map(::ask), tracker.path.offset(at, now), tracker.path.wobble(at, now), now, soft = true, melt = true)
        }
        override fun frame(t: Double): List<Drawn> {
            pagesUntil(t)
            glide.frame(t + T0); board.frame(t + T0, glide)
            // What is drawn now is on the screen [drawMs] later.
            shown += t to board.pieces.filter { !it.leaving }.map { Drawn(it.cover.photo, it.top, it.bottom) }
            while (shown.size > 1 && shown[1].first <= t - drawMs) shown.removeFirst()
            return shown.first().second
        }
        private companion object { const val T0 = 10_000L }
    }

    // ---- what the eye sees ------------------------------------------------------------------

    class Score {
        var frames = 0; var movingMs = 0.0
        val off = ArrayList<Float>()              // distance of a cover's edge from its photo's, per frame and edge
        var bareMs = 0.0                          // time in which more than 24 px of a covered photo show
        var bare = 0.0                            // height of photo that shows x time, px x s
        var bareWhole = 0.0                       // the same, only photos that were seen whole, and once Android has told about the motion
        var bareBlind = 0.0                       // ... and before that
        var over = 0.0                            // height covered for nothing x time, px x s
        var jumps = 0; var worstJump = 0f         // an edge moves against its photo by more than 14 px (5 dp) in one frame
        var worstBare = 0f
        fun add(o: Score) { frames += o.frames; movingMs += o.movingMs; off += o.off; bareMs += o.bareMs; bare += o.bare; bareWhole += o.bareWhole; bareBlind += o.bareBlind; over += o.over; jumps += o.jumps
            worstJump = max(worstJump, o.worstJump); worstBare = max(worstBare, o.worstBare) }
        /** px of photo that show, on average while it moves; [wholeShows]: of photos that were covered whole. */
        val shows get() = bare * 1000 / movingMs
        val wholeShows get() = bareWhole * 1000 / movingMs
        val mean get() = off.average()
        val slips get() = jumps.toDouble() / off.size
        fun line(): String {
            off.sort()
            val s = movingMs / 1000
            return "off mean %5.1f p95 %5.0f worst %5.0f | slips %4.1f%% of edge-frames, worst %4.0f | bare %6.1f px (whole ones %5.1f, blind %4.1f), >24px %4.1f%% of the time, worst %4.0f | over %6.1f px".format(java.util.Locale.US,
                off.average(), off[(off.size * 0.95).toInt()], off.last(), 100.0 * jumps / off.size, worstJump, bare / s, bareWhole / s, bareBlind / s, 100 * bareMs / movingMs, worstBare, over / s)
        }
    }

    /** Draws [way] over the tape's frames. Counts only photos that have a cover already; [on] gets every frame (for the page with both ways side by side). */
    fun play(tape: Tape, way: Way, first: List<Box>, on: ((Double, Int, List<Drawn>) -> Unit)? = null): Score {
        val s = Score()
        class Todo(val at: Double, val run: () -> Unit)
        val todo = ArrayList<Todo>()
        val known = first.map { it.photo }.toHashSet()
        /** Photos that were seen whole: their covers only have to stay on them. The others are still coming in. */
        val whole = first.filter { it.whole }.map { it.photo }.toHashSet()
        for (e in tape.events) todo += Todo(e.came) { way.event(e) }
        for (c in tape.scans) { todo += Todo(c.caught) { way.caught(c) }; todo += Todo(c.done) { way.scan(c); c.boxes.forEach { known += it.photo; if (it.whole) whole += it.photo } } }
        for (t in tape.motion.touches) todo += Todo(t + 5) { way.touch(t + 5) }
        todo.sortBy { it.at }
        var i = 0
        val lastTop = HashMap<Int, Float>(); val lastBottom = HashMap<Int, Float>()
        val moveEnd = tape.motion.end + 250
        var movedAt = -1e9; var blind = false; var cameBefore = 0
        for (k in tape.frames.indices) {
            val t = k * tape.frameMs
            // Blind: the content set off, and Android has not said a word yet.
            val came = tape.events.count { it.came <= t }
            if (k > 0 && tape.frames[k] != tape.frames[k - 1]) { if (t - movedAt > 130) blind = true; movedAt = t }
            if (came > cameBefore) { blind = false; cameBefore = came }
            while (i < todo.size && todo[i].at <= t) todo[i++].run()
            val drawn = way.frame(t)
            val y = tape.frames[k]
            on?.invoke(t, y, drawn)
            s.frames++
            if (t <= moveEnd) s.movingMs += tape.frameMs
            var bare = 0f; var over = 0f
            for (d in drawn) {
                // The part of the cover that lies on no photo to hide.
                var free = min(d.bottom, tape.bottom.toFloat()) - max(d.top, tape.top.toFloat())
                if (free <= 0) continue
                for (p in known) { val ph = tape.photos[p]
                    free -= max(0f, min(min(d.bottom, tape.bottom.toFloat()), (ph.bottom - y).toFloat()) - max(max(d.top, tape.top.toFloat()), (ph.top - y).toFloat())) }
                over += max(0f, free)
            }
            for (p in known) {
                val ph = tape.photos[p]
                val top = max(ph.top - y, tape.top); val bottom = min(ph.bottom - y, tape.bottom)
                if (bottom - top < 24) { lastTop.remove(p); lastBottom.remove(p); continue }
                val c = drawn.maxByOrNull { min(it.bottom, bottom.toFloat()) - max(it.top, top.toFloat()) }
                if (c == null || min(c.bottom, bottom.toFloat()) - max(c.top, top.toFloat()) <= 0) { bare += bottom - top; continue }
                val shows = max(0f, c.top - top) + max(0f, bottom - c.bottom)
                bare += shows
                if (p !in whole) continue
                if (blind) { s.bareBlind += shows * tape.frameMs / 1000; lastTop.remove(p); lastBottom.remove(p); continue }
                s.bareWhole += shows * tape.frameMs / 1000
                // Edges that the screen does not cut.
                // Nor those of a cover that reaches to the row's end on purpose, because the whole row is covered.
                val row = tape.top == 0
                if (ph.top - y > tape.top && !(row && c.top <= tape.top)) edge(s, p, c.top - (ph.top - y), lastTop) else lastTop.remove(p)
                if (ph.bottom - y < tape.bottom && !(row && c.bottom >= tape.bottom)) edge(s, p, c.bottom - (ph.bottom - y), lastBottom) else lastBottom.remove(p)
            }
            s.bare += bare * tape.frameMs / 1000; s.over += over * tape.frameMs / 1000
            if (bare > 24) s.bareMs += tape.frameMs
            s.worstBare = max(s.worstBare, bare)
        }
        return s
    }

    private fun edge(s: Score, p: Int, off: Float, last: HashMap<Int, Float>) {
        s.off += abs(off)
        val was = last.put(p, off) ?: return
        val jump = abs(off - was)
        if (jump > 14) s.jumps++
        s.worstJump = max(s.worstJump, jump)
    }

    /** The covers of the still screen before the motion. */
    fun first(tape: Tape): List<Box> = tape.photos.mapIndexedNotNull { i, p ->
        val top = max(p.top, tape.top); val bottom = min(p.bottom, tape.bottom)
        val cut = tape.top <= AREA_TOP      // else the bars cut, and nobody knows
        if (bottom - top < if (tape.top == 0) 128 else 200) null else Box(top, bottom, cut && top == tape.top, cut && bottom == tape.bottom, i, top > tape.top && bottom < tape.bottom)
    }

    fun recordedGestures(): List<Motion> = ScrollReplay::class.java.getResourceAsStream("/scroll_gestures.txt")!!.bufferedReader().readLines()
        .filter { it.isNotBlank() && !it.startsWith("#") }.map(::recorded)
}
