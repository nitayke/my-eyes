package app.filterspike

/**
 * Where the soft keyboard lies over the app (31 Dec 2026). Our overlay is above it, so a cover of a photo that goes on behind the keyboard hid the keys.
 * The covers stay as they are, and only what lies on the keyboard is not drawn: when it closes they are whole again at once, without a scan.
 *
 * Pure (no android.*) so it runs in JVM unit tests. Rects are IntArray(left, top, right, bottom) on the screen.
 */
object Keyboard {
    /**
     * [windows]: the bounds of the input method's windows, as the system tells them: the part that takes touches. [before]: the last answer.
     * A keyboard may take the touches of the whole screen for a moment (an open popup of a key) although the app is still seen above it: no photo may show then, so the last answer stays.
     * On a wide [screen] it may really fill everything.
     */
    fun area(windows: List<IntArray>, screen: IntArray, before: List<IntArray>): List<IntArray> {
        val w = screen[2] - screen[0]; val h = screen[3] - screen[1]
        val seen = windows.filter { it[2] > it[0] && it[3] > it[1] }
        return if (h > w && seen.any { it[3] - it[1] > h * TALLEST }) before else seen.map { if (docked(it, screen)) intArrayOf(it[0], it[1], it[2], screen[3]) else it }
    }

    /**
     * It stands at the bottom, not floating. Then it is drawn down to the edge of the screen, also under its own bar with the button that closes it, but its touches end above
     * that bar (Redmi 13: 2328 of 2460): a cover stayed there for up to a second.
     */
    private fun docked(k: IntArray, screen: IntArray): Boolean =
        k[2] - k[0] >= (screen[2] - screen[0]) * WIDE && screen[3] - k[3] <= (screen[3] - screen[1]) * BAR

    /**
     * Where an opening keyboard will stand. The system tells its place late and in steps while it slides in (Redmi 13: the first one up to 300 ms after the event of the app, the last one another
     * 300 ms later), so covers that stay lay over keys that were already drawn. While it opens, the place where it stood last time counts at once.
     */
    class Opening {
        private var full: IntArray? = null
        private var highest: IntArray? = null
        private var until = 0L

        /** The app says that something opened in its window; it may be the keyboard. */
        fun expect(now: Long) { if (highest == null) until = maxOf(until, now + EXPECT_MS) }

        /** The keyboard's place as the system tells it; empty = none. */
        fun seen(real: List<IntArray>, screen: IntArray, now: Long) {
            val k = real.singleOrNull()?.takeIf { docked(it, screen) }
            if (real.isEmpty()) {
                if (highest != null) { full = highest; highest = null; until = now }
            } else if (k != null) {
                if (highest == null) until = now + SLIDE_MS
                if (highest.let { it == null || k[1] < it[1] }) highest = k
            }
        }

        /** What to leave free now. */
        fun area(real: List<IntArray>, screen: IntArray, now: Long): List<IntArray> {
            val f = full
            if (now >= until || f == null || f[2] != screen[2] || f[3] != screen[3]) return real
            val k = real.singleOrNull()
            return if (real.isEmpty() || k != null && docked(k, screen) && k[1] > f[1]) listOf(f) else real
        }

        /** ms until [area] may change by itself; 0 = it does not. */
        fun wait(now: Long): Long = if (now >= until) 0L else until - now
    }

    /** So long after the app's event a keyboard may still show. */
    const val EXPECT_MS = 350L
    /** From the first place that the system tells to the last, with room. */
    private const val SLIDE_MS = 600L

    /** The largest part of [r] that the keyboard leaves in sight; null = nothing worth a button. */
    fun visible(r: IntArray, keyboard: List<IntArray>): IntArray? =
        keyboard.fold(listOf(r)) { left, k -> left.flatMap { Behind.minus(it, k) } }.maxByOrNull { (it[2] - it[0]).toLong() * (it[3] - it[1]) }

    fun same(a: List<IntArray>, b: List<IntArray>) = a.size == b.size && a.indices.all { a[it].contentEquals(b[it]) }

    /** No keyboard is taller than this share of an upright screen. */
    private const val TALLEST = .75f
    /** A docked keyboard is this wide, and the bar under it no taller than this share of the screen. */
    private const val WIDE = .9f
    private const val BAR = .1f
}
