package app.filterspike

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * What a cover looks like (27 Dec 2026), made from the frame its photo was found in.
 *
 * [plate], the plain cover: a calm surface in a shade of the page it lies on, a little darker than a light page and a little lighter than a dark one, with a breath of the photo's
 * colour. It looks like a part of the app, in light and dark mode alike, and whatever the phone's own mode is.
 * [field], the blurred cover: the photo as a few soft clouds of its colours, too coarse for any shape. A plain cover starts with it too and settles into the plate, so the photo melts away
 * instead of being pasted over; both are opaque from the first frame.
 * The corners ([radius]) follow the photo's own: a square photo gets a square cover, so nothing of it looks out.
 *
 * Pure (no android.*) so it runs in JVM unit tests. Worker thread. Pixels of the frame are as [PhotoRegions.readPixels] gives them (0xAABBGGRR), the results are ARGB.
 */
class CoverLook(
    /** Size of [plate] and [field], which are stretched over the photo with a linear filter. */
    val w: Int, val h: Int,
    val plate: IntArray, val field: IntArray,
    /** Corner radius, px of the frame. */
    val radius: Float,
    /** A light surface: what lies on it is dark. */
    val light: Boolean,
    /** The thin line along the edge, ARGB. */
    val line: Int,
) {
    /** A captured frame: [px] row by row, [w] to a row. */
    class Frame(val px: IntArray, val w: Int, val h: Int) {
        fun has(x: Int, y: Int) = x in 0 until w && y in 0 until h
        fun at(x: Int, y: Int) = px[y * w + x]
    }

    companion object {
        /** Colour clouds along the short side of a photo. */
        private const val CELLS = 6
        private const val MAX_CELLS = 14
        /** Points looked at along each side of a cell. */
        private const val POINTS = 6
        /** Pixels per cell of the result: enough that the linear filter shows no edges. */
        private const val FINE = 5

        /** The page's shade: this much darker on a light page, this much towards white on a dark one. */
        private const val DARKER = 0.105f
        private const val LIGHTER = 0.095f
        /** A black page's surface must still be seen. */
        private const val MIN_DARK = 30f
        private const val TINT = 0.10f
        private const val MAX_TINT = 7f
        /** Light from above. */
        private const val SHEEN = 3f
        /** The photo's light and dark, so faint that the surface is not a flat box. */
        private const val CLOUDS = 0.10f
        private const val MAX_CLOUDS = 9f
        /** The blurred cover: this much of the photo's colour is taken away. */
        private const val GREYER = 0.35f

        private const val SAME_COLOR = 16
        private const val NO_PAGE = 0xFF131110.toInt()      // a photo or video over the whole screen: a dark surface (0xAABBGGRR)

        private fun r(p: Int) = p and 0xFF
        private fun g(p: Int) = (p shr 8) and 0xFF
        private fun b(p: Int) = (p shr 16) and 0xFF
        private fun luma(r: Float, g: Float, b: Float) = 0.299f * r + 0.587f * g + 0.114f * b
        private fun near(p: Int, q: Int, tol: Int = SAME_COLOR) = abs(r(p) - r(q)) <= tol && abs(g(p) - g(q)) <= tol && abs(b(p) - b(q)) <= tol

        /**
         * The background of the app's page: the colour that most of [area] has outside [photos] (left, top, right, bottom). For covers whose own surroundings say nothing, as in a grid.
         */
        fun page(f: Frame, area: IntArray, photos: List<IntArray>): Int {
            val seen = ArrayList<Int>()
            for (j in 0 until 48) for (i in 0 until 24) {
                val x = area[0] + (2 * i + 1) * (area[2] - area[0]) / 48; val y = area[1] + (2 * j + 1) * (area[3] - area[1]) / 96
                if (f.has(x, y) && photos.none { x >= it[0] - 4 && x < it[2] + 4 && y >= it[1] - 4 && y < it[3] + 4 }) seen += f.at(x, y)
            }
            return if (seen.size < 24) NO_PAGE else common(seen, 0.2f) ?: NO_PAGE
        }

        /** The middle of the largest group of like colours, if it is at least [share] of all. */
        private fun common(all: List<Int>, share: Float): Int? {
            if (all.isEmpty()) return null
            val groups = all.groupingBy { (r(it) shr 4) or (g(it) shr 4 shl 4) or (b(it) shr 4 shl 8) }.eachCount()
            val top = groups.maxByOrNull { it.value }!!.key
            val mid = ((top and 15) * 16 + 8) or (((top shr 4) and 15) * 16 + 8 shl 8) or (((top shr 8) and 15) * 16 + 8 shl 16)
            val like = all.filter { near(it, mid, 14) }
            if (like.size < all.size * share) return null
            fun mid(c: (Int) -> Int) = like.map(c).sorted()[like.size / 2]
            return (0xFF shl 24) or (mid(::b) shl 16) or (mid(::g) shl 8) or mid(::r)
        }

        /** The colour right around [box], when it is one: the card of a feed, a chat's bubble. */
        private fun around(f: Frame, box: IntArray): Int? {
            val seen = ArrayList<Int>()
            for (d in intArrayOf(5, 9)) for (i in 0 until 16) {
                val x = box[0] + (2 * i + 1) * (box[2] - box[0]) / 32; val y = box[1] + (2 * i + 1) * (box[3] - box[1]) / 32
                for ((px, py) in arrayOf(x to box[1] - d, x to box[3] - 1 + d, box[0] - d to y, box[2] - 1 + d to y)) if (f.has(px, py)) seen += f.at(px, py)
            }
            return if (seen.size < 32) null else common(seen, 0.55f)
        }

        /**
         * The look of a cover over [box] (left, top, right, bottom in the frame). [page]: see [page]. [openTop], [openBottom]: the photo is cut there, its corners are not in the frame.
         */
        fun of(f: Frame, box: IntArray, page: Int, openTop: Boolean = false, openBottom: Boolean = false): CoverLook {
            val bw = max(1, box[2] - box[0]); val bh = max(1, box[3] - box[1])
            val short = min(bw, bh).toFloat()
            val cw = (bw / short * CELLS).roundToInt().coerceIn(3, MAX_CELLS); val ch = (bh / short * CELLS).roundToInt().coerceIn(3, MAX_CELLS)
            val cells = cells(f, box, cw, ch)
            val near = around(f, box)
            val back = near ?: page
            // The surface: the page's own colour, somewhat greyer, a step darker or lighter.
            val br = r(back).toFloat(); val bg = g(back).toFloat(); val bb = b(back).toFloat()
            val bl = luma(br, bg, bb)
            val light = bl >= 128
            val mean = FloatArray(3) { c -> var s = 0f; for (i in 0 until cw * ch) s += cells[c][i]; s / (cw * ch) }
            val ml = luma(mean[0], mean[1], mean[2])
            val base = FloatArray(3) { c ->
                val own = floatArrayOf(br, bg, bb)[c].let { it + (bl - it) * 0.2f }
                val step = if (light) own * (1 - DARKER) else max(own + (255 - own) * LIGHTER, MIN_DARK)
                step + ((mean[c] - ml) * TINT).coerceIn(-MAX_TINT, MAX_TINT)
            }
            val w = cw * FINE; val h = ch * FINE
            val plate = IntArray(w * h); val field = IntArray(w * h)
            val fine = Array(3) { smooth(cells[it], cw, ch, w, h) }
            for (y in 0 until h) {
                val sheen = SHEEN * (1 - 2f * y / (h - 1))
                for (x in 0 until w) {
                    val i = y * w + x
                    val fr = fine[0][i]; val fg = fine[1][i]; val fb = fine[2][i]
                    fun faint(v: Float, c: Int) = base[c] + sheen + ((v - mean[c]) * CLOUDS).coerceIn(-MAX_CLOUDS, MAX_CLOUDS)
                    plate[i] = argb(faint(fr, 0), faint(fg, 1), faint(fb, 2))
                    val l = luma(fr, fg, fb)
                    // A little calmer than the photo, and leaning to the surface.
                    fun calm(v: Float, c: Int) = (v + (l - v) * GREYER).let { it + (base[c] - it) * if (light) 0.20f else 0.30f } + sheen
                    field[i] = argb(calm(fr, 0), calm(fg, 1), calm(fb, 2))
                }
            }
            val line = if (light) 0x12000000 else 0x14FFFFFF
            return CoverLook(w, h, plate, field, if (near == null) 0f else radius(f, box, near, openTop, openBottom), light, line)
        }

        private fun argb(r: Float, g: Float, b: Float): Int =
            (0xFF shl 24) or (r.roundToInt().coerceIn(0, 255) shl 16) or (g.roundToInt().coerceIn(0, 255) shl 8) or b.roundToInt().coerceIn(0, 255)

        /** Mean colours of [cw] x [ch] parts of the box, each mixed with its neighbours. */
        private fun cells(f: Frame, box: IntArray, cw: Int, ch: Int): Array<FloatArray> {
            val out = Array(3) { FloatArray(cw * ch) }
            val nx = cw * POINTS; val ny = ch * POINTS
            for (j in 0 until ny) {
                val y = (box[1] + ((j + 0.5f) * (box[3] - box[1]) / ny).toInt()).coerceIn(0, f.h - 1)
                for (i in 0 until nx) {
                    val x = (box[0] + ((i + 0.5f) * (box[2] - box[0]) / nx).toInt()).coerceIn(0, f.w - 1)
                    val p = f.at(x, y); val c = j / POINTS * cw + i / POINTS
                    out[0][c] += r(p).toFloat(); out[1][c] += g(p).toFloat(); out[2][c] += b(p).toFloat()
                }
            }
            for (ch3 in out) {
                for (i in ch3.indices) ch3[i] /= (POINTS * POINTS).toFloat()
                val t = ch3.copyOf()
                for (y in 0 until ch) for (x in 0 until cw) {
                    var s = 0f
                    for (dy in -1..1) for (dx in -1..1) s += t[(y + dy).coerceIn(0, ch - 1) * cw + (x + dx).coerceIn(0, cw - 1)]
                    ch3[y * cw + x] = s / 9f
                }
            }
            return out
        }

        /** Uniform cubic B-spline: soft everywhere, no cell can be made out. */
        private fun smooth(a: FloatArray, cw: Int, ch: Int, w: Int, h: Int): FloatArray {
            val row = FloatArray(w * ch)
            val k = FloatArray(4)
            for (x in 0 until w) {
                val at = (x + 0.5f) * cw / w - 0.5f; val i = kotlin.math.floor(at).toInt(); weights(at - i, k)
                for (y in 0 until ch) { var s = 0f; for (n in 0..3) s += k[n] * a[y * cw + (i - 1 + n).coerceIn(0, cw - 1)]; row[y * w + x] = s }
            }
            val out = FloatArray(w * h)
            for (y in 0 until h) {
                val at = (y + 0.5f) * ch / h - 0.5f; val i = kotlin.math.floor(at).toInt(); weights(at - i, k)
                for (x in 0 until w) { var s = 0f; for (n in 0..3) s += k[n] * row[(i - 1 + n).coerceIn(0, ch - 1) * w + x]; out[y * w + x] = s }
            }
            return out
        }

        private fun weights(t: Float, k: FloatArray) {
            val t2 = t * t; val t3 = t2 * t
            k[0] = (1 - 3 * t + 3 * t2 - t3) / 6; k[1] = (4 - 6 * t2 + 3 * t3) / 6; k[2] = (1 + 3 * t + 3 * t2 - 3 * t3) / 6; k[3] = t3 / 6
        }

        // ---- corners ----------------------------------------------------------------------

        /** On the diagonal a round corner starts this share of its radius away from the box's corner. */
        private const val DIAGONAL = 0.29289f
        /** A bit less round than the photo: the page may show in the corner, the photo never. */
        private const val SAFE = 0.9f
        private const val MIN_RADIUS = 6f
        /** Rounder than this, px, only a round photo is (its radius is about half its side). */
        private const val MAX_CARD = 90f
        private const val ROUND = 0.8f

        /** The radius of the photo's own corners; 0 when they are square, differ, or cannot be told. [back]: the colour around the photo. */
        private fun radius(f: Frame, box: IntArray, back: Int, openTop: Boolean, openBottom: Boolean): Float {
            val most = min(box[2] - box[0], box[3] - box[1]) / 2f
            val found = ArrayList<Float>(4)
            for (c in 0..3) {
                if (if (c < 2) openTop else openBottom) continue
                val right = c % 2 == 1
                val x = if (right) box[2] - 1 else box[0]; val y = if (c < 2) box[1] else box[3] - 1
                val r = corner(f, x, y, if (right) -1 else 1, if (c < 2) 1 else -1, back, most)
                if (r < MIN_RADIUS) return 0f
                found += r
            }
            val least = found.minOrNull() ?: return 0f
            // An app rounds all corners alike. One may look rounder: the photo has the page's colour there.
            if (found.count { it <= least * 1.4f + 4 } < min(3, found.size)) return 0f
            return if (least > MAX_CARD && least < most * ROUND) 0f else least
        }

        /** The corner at ([x], [y]); ([sx], [sy]) points into the photo. */
        private fun corner(f: Frame, x: Int, y: Int, sx: Int, sy: Int, back: Int, most: Float): Float {
            fun isPage(dx: Int, dy: Int) = f.has(x + sx * dx, y + sy * dy) && near(f.at(x + sx * dx, y + sy * dy), back)
            // How far the page goes on inwards.
            val lim = (most * DIAGONAL).toInt() + 2
            var d = 0
            while (d <= lim && isPage(d, d)) d++
            if (d > lim) return 0f                                       // no edge to be seen: a photo as dark as its page
            var r = min(most, d / DIAGONAL * SAFE)
            while (r >= MIN_RADIUS) {
                // Whatever a cover this round leaves open must be page, row by row, the soft edge of its curve too.
                var clean = true
                var row = 0
                while (clean && row < r) {
                    val dy = r - row - 0.5f
                    val open = ceil(r - sqrt(max(0f, r * r - dy * dy))).toInt()
                    clean = open <= 0 || isPage(open - 1, row) && isPage(open / 2, row) && isPage(0, row)
                    row++
                }
                if (clean) return r
                r *= 0.93f
            }
            return 0f
        }
    }
}
