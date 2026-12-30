package app.filterspike

import kotlin.math.max
import kotlin.math.min

/**
 * A menu, a dialog or a sheet that opens over the app has a window of its own, and from then on only that window is photographed. So the covers of the photos behind it used to go, and
 * the photos stayed in sight around it until it closed (code review of 25 Dec 2026). Now they stay wherever the new window does not hide them: its picture is empty (alpha 0) there.
 *
 * Pure (no android.*) so it runs in JVM unit tests. Rects are IntArray(left, top, right, bottom) on the screen.
 */
object Behind {
    /** The picture of a window as [PhotoRegions.readPixels] gives it (alpha in the top byte); its upper left corner is at ([x], [y]) on the screen. */
    class Picture(val px: IntArray, val w: Int, val h: Int, val x: Int, val y: Int) {
        val box get() = intArrayOf(x, y, x + w, y + h)

        fun hides(sx: Int, sy: Int): Boolean {
            val i = sx - x; val j = sy - y
            return i in 0 until w && j in 0 until h && (px[j * w + i] ushr 24) >= SOLID
        }

        /** The box of everything inside [area] that the window hides; null = nothing. */
        fun hidden(area: IntArray): IntArray? {
            var l = Int.MAX_VALUE; var t = Int.MAX_VALUE; var r = Int.MIN_VALUE; var b = Int.MIN_VALUE
            var sy = area[1] + STEP / 2
            while (sy < area[3]) {
                var sx = area[0] + STEP / 2
                while (sx < area[2]) {
                    if (hides(sx, sy)) { l = min(l, sx); r = max(r, sx); t = min(t, sy); b = max(b, sy) }
                    sx += STEP
                }
                sy += STEP
            }
            return if (r < l) null else intArrayOf(l - STEP / 2, t - STEP / 2, r + STEP / 2, b + STEP / 2)
        }

        /** No menu, dialog or sheet reaches the upper edge of the screen; a screen of an app does, also one with a hole for a video that has not started. */
        fun openAbove(): Boolean {
            var solid = 0; var all = 0
            for (i in STEP / 2 until w step STEP) { all++; if (hides(x + i, y + EDGE)) solid++ }
            return solid * 10 < all
        }
    }

    /**
     * What [window] leaves in sight of each of [covers]: all of it, up to four strips around the window, or nothing. Null = it took the place of the whole screen, and nothing behind it
     * can be seen any more. A window as large as the [screen] that was photographed before it was drawn leaves nothing for now: its next picture tells.
     */
    fun around(covers: List<IntArray>, window: Picture, screen: IntArray): List<List<IntArray>>? {
        val whole = window.w >= (screen[2] - screen[0]) * WHOLE && window.h >= (screen[3] - screen[1]) * WHOLE
        return when {
            window.hidden(window.box) == null -> covers.map { if (whole) emptyList() else minus(it, window.box) }
            whole && !window.openAbove() -> null
            else -> covers.map { minus(it, window.hidden(it)) }
        }
    }

    /** [cover] without [hole]. Strips too thin to show anything of a photo are left out. */
    fun minus(cover: IntArray, hole: IntArray?): List<IntArray> {
        if (hole == null) return listOf(cover)
        val l = max(cover[0], hole[0]); val t = max(cover[1], hole[1]); val r = min(cover[2], hole[2]); val b = min(cover[3], hole[3])
        if (l >= r || t >= b) return listOf(cover)
        return listOf(
            intArrayOf(cover[0], cover[1], cover[2], t), intArrayOf(cover[0], b, cover[2], cover[3]),
            intArrayOf(cover[0], t, l, b), intArrayOf(r, t, cover[2], b),
        ).filter { it[2] - it[0] >= THIN && it[3] - it[1] >= THIN }
    }

    /** Opaque sheet/menu/dialog content (>= 85% alpha); fainter menu shadows and dimmed backdrop scrims (~30-70%) let underlying photos show through and keep their covers. */
    private const val SOLID = 216
    /** Every so many pixels one is looked at. */
    private const val STEP = 8
    private const val THIN = 24
    /** How far from the upper edge [Picture.openAbove] looks, px. */
    private const val EDGE = 3
    /** A window with this share of the screen's width and height is as large as the screen (some begin below the status bar). */
    private const val WHOLE = .9f
}
