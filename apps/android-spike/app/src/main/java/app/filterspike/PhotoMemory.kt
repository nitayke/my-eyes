package app.filterspike

import android.graphics.Bitmap
import android.graphics.Rect

/**
 * Remembers each classified photo where it sits in the scrolled page (content coordinates: screen y + the
 * [ScrollTracker] offset at capture), with a coarse luma sample of it. A later region that lies inside a remembered
 * photo and shows the same pixels reuses that photo's scores: a photo cut by the screen edge while it scrolls away
 * keeps its cover (or stays uncovered) without running the classifier on the slice (user, 7 Dec 2026: slices gave
 * false covers and covers that came and went). A region larger than the remembered photo (a photo entering the
 * screen and now seen whole) is classified again and replaces the smaller entries inside it.
 *
 * Valid only while scrolling is tracked: the service calls [clear] on untracked motion, app or model change.
 * The pixel check also catches what tracking misses (content replaced in place). Photos classified whole also answer for regions
 * that the finder glues to a neighbour, and are found again in a carousel (24 Dec 2026, [placed]). Worker thread only.
 */
class PhotoMemory(private val capacity: Int = 48) {

    private class Entry(
        val pkg: String, val rect: Rect, val luma: ByteArray, val gw: Int, var scores: Modesty.Scores,
        /** Area of the photo when it was really classified; reuse by growth is measured against this, so it cannot drift. */
        val baseArea: Long,
        /** [ScrollTracker.x] when it was seen here. */
        val x: Int,
        /** Not a slice cut by the top or bottom of the screen, nor a strip at its side. */
        val whole: Boolean,
        val strip: Boolean,
        val atOneSide: Boolean,
        /** Cut by the top or the bottom of the screen when it was classified. */
        val cutAbove: Boolean,
    )

    private val entries = ArrayDeque<Entry>()
    var hits = 0; private set

    /** A remembered photo: where it is on the page (content coordinates) and its scores. [strip]: classified as a side strip. */
    class Hit(val page: Rect, val scores: Modesty.Scores, val baseArea: Long = 0L, val strip: Boolean = false, val whole: Boolean = false)

    /** A photo classified whole and on screen now: [box] = its visible part (bitmap coordinates), [page] = its remembered place. */
    class Placed(val box: Rect, val page: Rect, val scores: Modesty.Scores, val moved: Boolean, val atOneSide: Boolean)

    /**
     * The photos classified whole whose pixels are on screen now, newest first: at their place on the page, a little above
     * or below it (the scroll events lag behind the frame), or moved sideways with a carousel ([x]: [ScrollTracker.x] at this capture). They answer for regions that the finder cuts or glues otherwise
     * ([PhotoPlace.explained]). [view]: the visible content in bitmap coordinates; [dx], [dy]: page -> bitmap.
     */
    fun placed(pkg: String, bmp: Bitmap, raw: IntArray, view: Rect, dx: Int, dy: Int, x: Int): List<Placed> {
        val v = ints(view)
        val out = ArrayList<Placed>()
        var searched = 0
        for (e in entries) {
            if (e.pkg != pkg || !e.whole) continue
            val here = ints(e.rect, dx, dy)
            if (here[3] <= v[1] - PhotoPlace.SEARCH_PX || here[1] >= v[3] + PhotoPlace.SEARCH_PX) continue
            val step = e.x - x   // content moved left = the photo's box moves left
            // At the side of the screen while something scrolls sideways: perhaps a cut photo, so it answers only where it was cut.
            if (step != 0 && e.atOneSide) continue
            var at = here.takeIf { PhotoPlace.diff(e.luma, e.gw, raw, bmp.width, bmp.height, here, v) != null }
            val moved = at == null
            fun find(expected: Int, sideways: Boolean) =
                PhotoPlace.find(e.luma, e.gw, raw, bmp.width, bmp.height, here, expected, v, sideways)
            if (at == null && searched < MAX_SEARCHED) {
                searched++
                at = (if (step != 0) find(step, sideways = true) else null) ?: find(0, sideways = false)
            }
            if (at == null) continue
            val box = Rect(at[0], at[1], at[2], at[3])
            if (box.intersect(view)) out += Placed(box, e.rect, e.scores, moved, e.atOneSide)
        }
        return out
    }

    private fun ints(r: Rect, dx: Int = 0, dy: Int = 0) = intArrayOf(r.left + dx, r.top + dy, r.right + dx, r.bottom + dy)

    /**
     * The remembered photo that contains [region] (bitmap coordinates) of [bmp], whose page position is [content]
     * (same size, shifted by window offset and scroll), when its pixels still match; null otherwise. The whole part of
     * the photo inside [view] (page coordinates) must match, not only the region: a still strip of a video (its edge, the
     * app's buttons) used to bring back the cover of an earlier frame over the whole video (23 Dec 2026). A photo that was cut
     * by the screen when it was classified and now stands free is classified again ([PhotoPlace.cutThenFree]).
     */
    fun get(pkg: String, bmp: Bitmap, raw: IntArray, region: Rect, content: Rect, view: Rect): Hit? {
        val dx = region.left - content.left; val dy = region.top - content.top   // page -> bitmap
        val it = entries.iterator()
        while (it.hasNext()) {
            val e = it.next()
            if (e.pkg != pkg || !inside(content, e.rect)) continue
            if (PhotoPlace.cutThenFree(ints(e.rect), e.cutAbove, e.atOneSide, ints(content), ints(view))) continue
            if (!samePixels(e, bmp, raw, content, dx, dy)) continue
            val shown = Rect(e.rect)
            if (shown.intersect(view) && !samePixels(e, bmp, raw, shown, dx, dy)) continue
            it.remove(); entries.addFirst(e)
            hits++
            return Hit(e.rect, e.scores, strip = e.strip)
        }
        return null
    }

    /**
     * A photo that was classified smaller and has grown a little (it keeps entering the screen): [region] contains a
     * remembered photo, shows the same pixels over it, and is at most [GROW_MAX] times its classified area. Its scores
     * are reused while it keeps entering (user, 18 Dec 2026: do not classify the same photo again on every scroll step);
     * once it stands free on the screen it is classified again ([PhotoPlace.mayReuseGrown]). Null otherwise.
     */
    fun getGrown(pkg: String, bmp: Bitmap, raw: IntArray, region: Rect, content: Rect, view: Rect): Hit? {
        val c = ints(content); val v = ints(view)
        val dx = region.left - content.left; val dy = region.top - content.top
        for (e in entries) {
            if (e.pkg != pkg || e.strip || !inside(e.rect, content)) continue   // a strip says nothing about its photo
            if (!PhotoPlace.mayReuseGrown(ints(e.rect), c, v, e.baseArea, GROW_MAX)) continue
            if (!samePixels(e, bmp, raw, e.rect, dx, dy)) continue
            return Hit(e.rect, e.scores, e.baseArea)
        }
        return null
    }

    /**
     * Remembered photos that overlap [view] (the visible content, page coordinates; [dx], [dy]: page -> bitmap) and
     * still show the same pixels there, except [skip]. The finder may cut, merge or miss a photo from one scan to the
     * next; its remembered box keeps the cover on the photo itself while it scrolls (user, 7 Dec 2026). A photo that was
     * classified while cut by the screen edge and now stands free inside [view] is skipped ([PhotoPlace.cutThenFree]),
     * unless its verdict was to cover it ([isCovered]): a cover is never forgotten because the finder missed the photo.
     */
    fun visible(
        pkg: String, bmp: Bitmap, raw: IntArray, view: Rect, dx: Int, dy: Int, skip: Set<Rect>,
        isCovered: (Modesty.Scores) -> Boolean,
    ): List<Hit> {
        val out = ArrayList<Hit>()
        val v = ints(view)
        for (e in entries) {
            if (e.pkg != pkg || e.rect in skip) continue
            val w = Rect(e.rect)
            if (!w.intersect(view)) continue
            if ((e.cutAbove || e.atOneSide) && !isCovered(e.scores) && PhotoPlace.cutThenFree(ints(e.rect), e.cutAbove, e.atOneSide, ints(w), v)) continue
            if (samePixels(e, bmp, raw, w, dx, dy)) out += Hit(e.rect, e.scores, strip = e.strip, whole = e.whole)
        }
        return out
    }

    /** [view]: the visible content (page coordinates); [x]: [ScrollTracker.x] at this capture. */
    fun put(
        pkg: String, bmp: Bitmap, raw: IntArray, region: Rect, content: Rect, view: Rect, x: Int,
        scores: Modesty.Scores, baseArea: Long = 0L,
    ) {
        val c = ints(content); val v = ints(view)
        val dx = region.left - content.left; val dy = region.top - content.top
        // A photo seen whole replaces the slices of it remembered before. A new score for most of a larger remembered photo
        // means its pixels changed (a video): the old score must not come back when a later frame looks like it again.
        // Kept: a whole photo whose pixels are still there inside a much wider region (the finder glued it to its neighbour), and
        // one that a carousel moved away (it is looked for at its new place).
        entries.removeAll { e ->
            e.pkg == pkg && (inside(e.rect, content) || coversMost(content, e.rect)) &&
                !(e.whole && e.x != x && !e.atOneSide) &&
                !(e.whole && inside(e.rect, content) && content.width() > e.rect.width() * WIDER && samePixels(e, bmp, raw, e.rect, dx, dy))
        }
        val strip = PhotoPlace.isSideStrip(c, v)
        val r = ints(region)
        entries.addFirst(Entry(pkg, Rect(content), PhotoPlace.sample(raw, bmp.width, r), PhotoPlace.gridW(r), scores,
            if (baseArea > 0) baseArea else content.width().toLong() * content.height(),
            x, whole = PhotoPlace.isWhole(c, v), strip = strip, atOneSide = PhotoPlace.atOneSide(c, v), cutAbove = PhotoPlace.cutAbove(c, v)))
        while (entries.size > capacity) entries.removeLast()
    }

    /** [now] stands for [old] from here on ([ScoreCache.replace]). */
    fun replace(old: Modesty.Scores, now: Modesty.Scores) = entries.forEach { if (it.scores === old) it.scores = now }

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

    /** The same pixels as remembered over [window] (page coordinates); [dx], [dy]: page -> bitmap. */
    private fun samePixels(e: Entry, bmp: Bitmap, raw: IntArray, window: Rect, dx: Int, dy: Int): Boolean =
        PhotoPlace.diff(e.luma, e.gw, raw, bmp.width, bmp.height, ints(e.rect, dx, dy), ints(window, dx, dy)) != null

    companion object {
        const val TOL = PhotoPlace.TOL
        /** A grown crop reuses the scores while its area is at most this times the classified area. */
        const val GROW_MAX = 1.3
        /** A region this much wider than a whole photo inside it holds a neighbour too: it does not replace the photo. */
        const val WIDER = 1.25f
        /** At most this many photos a scan are looked for away from their place (cost). */
        const val MAX_SEARCHED = 8
    }
}
