package app.filterspike

import kotlin.math.abs

/**
 * Do the phone's own bars hide what scrolls under them (27 Dec 2026)? A cover that rides out at the top of a feed used to lie over the clock and the battery until the next scan cut it, three
 * times a second. Where the app paints one colour behind the status bar, the photo goes under it, and so may its cover ([CoverBoard]); where the photo shines through, it must not.
 *
 * Pure (no android.*). Worker thread.
 */
object ScreenBars {
    /**
     * [top], [bottom]: the rows of the screen between the bars. [plainTop], [plainBottom]: what the app's window shows beyond them is one colour, and not the colour of a photo that
     * ends there. Alone that proves nothing (the page may be empty there just now): the board waits for a photo that goes on under the bar.
     */
    class Seen(val top: Int, val bottom: Int, val plainTop: Boolean, val plainBottom: Boolean)

    /** [content]: the first row and the row after the last between the bars, in the frame; [dy]: from the frame to the screen. [photos] in the frame. */
    fun look(f: CoverLook.Frame, content: IntRange, dy: Int, photos: List<IntArray>): Seen {
        val top = content.first; val bottom = content.last
        return Seen(top + dy, bottom + dy,
            plain(f, 0 until top, photos.filter { abs(it[1] - top) <= EDGE }, top + INSIDE), plain(f, bottom until f.h, photos.filter { abs(it[3] - bottom) <= EDGE }, bottom - 1 - INSIDE))
    }

    /** No rows at all: the window ends at the bar, nothing of the app can be there. [inside]: a row of the photos that end at the bar. */
    private fun plain(f: CoverLook.Frame, rows: IntRange, photos: List<IntArray>, inside: Int): Boolean {
        if (rows.isEmpty()) return true
        val color = f.at(f.w / 2, rows.first + (rows.last - rows.first) / 2)
        for (j in 0 until ROWS) for (i in 0 until COLUMNS)
            if (!same(f.at((2 * i + 1) * f.w / (2 * COLUMNS), rows.first + (rows.last - rows.first) * j / (ROWS - 1)), color)) return false
        return photos.all { p ->
            val n = (0 until COLUMNS).count { i ->
                val x = p[0] + (2 * i + 1) * (p[2] - p[0]) / (2 * COLUMNS)
                f.has(x, inside) && !same(f.at(x, inside), color)
            }
            n >= COLUMNS / 3
        }
    }

    private fun same(p: Int, q: Int) = abs((p and 255) - (q and 255)) <= TOL && abs((p shr 8 and 255) - (q shr 8 and 255)) <= TOL && abs((p shr 16 and 255) - (q shr 16 and 255)) <= TOL

    private const val EDGE = 3
    private const val INSIDE = 6
    private const val ROWS = 5
    private const val COLUMNS = 36
    private const val TOL = 6
}
