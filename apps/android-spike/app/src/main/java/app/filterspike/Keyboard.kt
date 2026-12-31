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
