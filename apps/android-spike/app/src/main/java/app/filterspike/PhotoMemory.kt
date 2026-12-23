package app.filterspike

import android.graphics.Bitmap
import android.graphics.Rect
import kotlin.math.abs
import kotlin.math.max

/**
 * Remembers each classified photo where it sits in the scrolled page (content coordinates: screen y + the
 * [ScrollTracker] offset at capture), with a coarse luma sample of it. A later region that lies inside a remembered
 * photo and shows the same pixels reuses that photo's scores: a photo cut by the screen edge while it scrolls away
 * keeps its cover (or stays uncovered) without running the classifier on the slice (user, 7 Dec 2026: slices gave
 * false covers and covers that came and went). A region larger than the remembered photo (a photo entering the
 * screen and now seen whole) is classified again and replaces the smaller entries inside it.
 *
 * Valid only while scrolling is tracked: the service calls [clear] on untracked motion, app or model change.
 * The pixel check also catches what tracking misses (carousels, content replaced in place). Worker thread only.
 */
class PhotoMemory(private val capacity: Int = 48) {

    private class Entry(
        val pkg: String, val rect: Rect, val luma: ByteArray, val gw: Int, val scores: Modesty.Scores,
        /** Area of the photo when it was really classified; reuse by growth is measured against this, so it cannot drift. */
        val baseArea: Long,
    )

    private val entries = ArrayDeque<Entry>()
    var hits = 0; private set

    /** A remembered photo: where it is on the page (content coordinates) and its scores. */
    class Hit(val page: Rect, val scores: Modesty.Scores, val baseArea: Long = 0L)

    /**
     * The remembered photo that contains [region] (bitmap coordinates) of [bmp], whose page position is [content]
     * (same size, shifted by window offset and scroll), when its pixels still match; null otherwise. The whole part of
     * the photo inside [view] (page coordinates) must match, not only the region: a still strip of a video (its edge, the
     * app's buttons) used to bring back the cover of an earlier frame over the whole video (23 Dec 2026).
     */
    fun get(pkg: String, bmp: Bitmap, raw: IntArray, region: Rect, content: Rect, view: Rect): Hit? {
        val dx = region.left - content.left; val dy = region.top - content.top   // page -> bitmap
        val it = entries.iterator()
        while (it.hasNext()) {
            val e = it.next()
            if (e.pkg != pkg || !inside(content, e.rect)) continue
            if (!samePixels(e, bmp, raw, content, dx, dy)) continue
            val shown = Rect(e.rect)
            if (shown.intersect(view) && !samePixels(e, bmp, raw, shown, dx, dy)) continue
            it.remove(); entries.addFirst(e)
            hits++
            return Hit(e.rect, e.scores)
        }
        return null
    }

    /**
     * A photo that was classified smaller and has grown a little (it keeps entering the screen): [region] contains a
     * remembered photo, shows the same pixels over it, and is at most [GROW_MAX] times its classified area. Its scores
     * are reused (user, 18 Dec 2026: do not classify the same photo again as more of it shows). Null otherwise.
     */
    fun getGrown(pkg: String, bmp: Bitmap, raw: IntArray, region: Rect, content: Rect): Hit? {
        val dx = region.left - content.left; val dy = region.top - content.top
        val area = content.width().toLong() * content.height()
        for (e in entries) {
            if (e.pkg != pkg || !inside(e.rect, content)) continue
            if (area > e.baseArea * GROW_MAX) continue
            if (!samePixels(e, bmp, raw, e.rect, dx, dy)) continue
            return Hit(e.rect, e.scores, e.baseArea)
        }
        return null
    }

    /**
     * Remembered photos that overlap [view] (the visible content, page coordinates; [dx], [dy]: page -> bitmap) and
     * still show the same pixels there, except [skip]. The finder may cut, merge or miss a photo from one scan to the
     * next; its remembered box keeps the cover on the photo itself while it scrolls (user, 7 Dec 2026).
     */
    fun visible(pkg: String, bmp: Bitmap, raw: IntArray, view: Rect, dx: Int, dy: Int, skip: Set<Rect>): List<Hit> {
        val out = ArrayList<Hit>()
        for (e in entries) {
            if (e.pkg != pkg || e.rect in skip) continue
            val w = Rect(e.rect)
            if (!w.intersect(view)) continue
            if (samePixels(e, bmp, raw, w, dx, dy)) out += Hit(e.rect, e.scores)
        }
        return out
    }

    fun put(pkg: String, bmp: Bitmap, raw: IntArray, region: Rect, content: Rect, scores: Modesty.Scores, baseArea: Long = 0L) {
        // A photo seen whole replaces the slices of it remembered before. A new score for most of a larger remembered photo
        // means its pixels changed (a video): the old score must not come back when a later frame looks like it again.
        entries.removeAll { it.pkg == pkg && (inside(it.rect, content) || coversMost(content, it.rect)) }
        val gw = max(1, region.width() / STEP); val gh = max(1, region.height() / STEP)
        val luma = ByteArray(gw * gh)
        for (y in 0 until gh) for (x in 0 until gw) {
            luma[y * gw + x] = lumaAt(bmp, raw, region.left + x * STEP + STEP / 2, region.top + y * STEP + STEP / 2).toByte()
        }
        entries.addFirst(Entry(pkg, Rect(content), luma, gw, scores, if (baseArea > 0) baseArea else content.width().toLong() * content.height()))
        while (entries.size > capacity) entries.removeLast()
    }

    fun clear() { entries.clear() }

    /** [a] covers at least half of [b]. */
    private fun coversMost(a: Rect, b: Rect): Boolean {
        val o = Rect(a)
        return o.intersect(b) && 2L * o.width() * o.height() >= b.width().toLong() * b.height()
    }

    /** [a] lies inside [b], give or take [TOL] px per side (region edges move with the cell grid and growing). */
    private fun inside(a: Rect, b: Rect) =
        a.left >= b.left - TOL && a.right <= b.right + TOL && a.top >= b.top - TOL && a.bottom <= b.bottom + TOL &&
            a.width() > 0 && a.height() > 0

    /** Mean luma difference over [window] (page coordinates), sampled on the remembered grid. */
    private fun samePixels(e: Entry, bmp: Bitmap, raw: IntArray, window: Rect, dx: Int, dy: Int): Boolean {
        val gh = e.luma.size / e.gw
        var sum = 0; var n = 0; var bad = 0
        for (y in 0 until gh) {
            val cy = e.rect.top + y * STEP + STEP / 2
            if (cy < window.top || cy >= window.bottom) continue
            for (x in 0 until e.gw) {
                val cx = e.rect.left + x * STEP + STEP / 2
                if (cx < window.left || cx >= window.right) continue
                val bx = cx + dx; val by = cy + dy
                if (bx < 0 || by < 0 || bx >= bmp.width || by >= bmp.height) continue
                val d = abs(lumaAt(bmp, raw, bx, by) - (e.luma[y * e.gw + x].toInt() and 0xFF))
                sum += d; n++
                if (d > BAD_DIFF) bad++
            }
        }
        // Too few samples to tell (a sliver): not a match, the slice is classified (or covered unclassified).
        return n >= MIN_SAMPLES && sum <= MEAN_DIFF * n && bad * 10 <= n
    }

    private fun lumaAt(bmp: Bitmap, raw: IntArray, x: Int, y: Int): Int {
        val p = raw[y * bmp.width + x]   // 0xAABBGGRR
        return (299 * (p and 0xFF) + 587 * ((p shr 8) and 0xFF) + 114 * ((p shr 16) and 0xFF)) / 1000
    }

    companion object {
        /** Sample spacing in screen px. */
        const val STEP = 16
        const val TOL = 48
        const val MIN_SAMPLES = 24
        /** A grown crop reuses the scores while its area is at most this times the classified area. */
        const val GROW_MAX = 1.3
        /** Same photo after a scroll: small differences from resampling and video frames. */
        const val MEAN_DIFF = 14
        const val BAD_DIFF = 60
    }
}
