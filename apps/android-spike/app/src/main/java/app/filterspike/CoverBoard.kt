package app.filterspike

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * The covers as they are drawn, from one scan to the next (27 Dec 2026). A scan finds the same photo a few pixels off, cut, or not at all, and simply putting its boxes
 * in place of the old ones made every cover twitch about three times a second while scrolling. Here a cover keeps its identity: a new box of the same photo only moves the
 * edges that really changed, outwards at once and inwards softly, and a cover that a scan takes back fades out instead of vanishing. It keeps its look too ([Piece.dress]).
 *
 * It also learns from the boxes what no scroll event tells:
 * - *Cut photos.* A photo that goes on beyond the visible part is covered as it comes in, not only at the next scan. The screen's edge is known ([Ask.openBottom]); where an
 *   app's own bar cuts, a photo's edge stays at one place on the screen while the rest of it moves ([floor], [ceiling]).
 * - *What does not scroll.* The same picture at the same place although the content went on (a player above a list) is not moved with the content any more.
 * - *Where the content ends.* A photo that goes under the status bar takes its cover along ([ScreenBars]), and so does one that leaves a list whose bounds are known ([within]).
 *
 * A cover that scrolled off the screen is remembered ([away]): when the user comes back to its photo it is there at once, and the next scan decides ([screen] must be known).
 *
 * A row of photos that scrolls sideways takes along only the covers inside it ([slide]).
 *
 * Boxes are kept in content coordinates (screen + scroll offset); [CoverGlide] brings them to the screen. Pure (no android.*), main thread only.
 *
 * [alike]: two covers show the same picture.
 */
class CoverBoard<C : Any>(private val alike: (C, C) -> Boolean = { _, _ -> false }) {
    /**
     * A cover that a scan asks for: [rect] is (left, top, right, bottom) on the screen of its frame. [openTop] / [openBottom]: the photo went on beyond the visible part there.
     * [still]: it is known not to scroll ([Behind]).
     */
    class Ask<C>(val cover: C, val rect: IntArray, val openTop: Boolean = false, val openBottom: Boolean = false, val still: Boolean = false)

    class Piece<C>(var cover: C, internal val box: FloatArray, internal var seen: IntArray, internal var seenAt: Float) {
        /** What is drawn, content coordinates: [box] and room for its [doubt], or still on the way back to that. */
        internal val shown = box.copyOf()
        /** How far off each edge of [box] may be, px: [put]'s wobble when it was measured. */
        internal val doubt = FloatArray(4)
        /** [box] as a scan of the still screen had it, whole: the truth that [strayed] compares with. */
        internal var rest: FloatArray? = null
        /** [box] as the last scan had it that saw the photo whole: what comes back after it was off the screen. */
        internal var whole: FloatArray? = null
        /** The offset [whole] was seen at. */
        internal var wholeAt = 0f
        /** It came back from [away], and no scan has asked for it since. */
        internal var back = false
        /** In [away] although it is on the screen: the offset at which a scan at rest did not see it. */
        internal var hidden = Float.NaN
        /** The user opened it, or it was taken back: never kept or brought back. */
        internal var forgotten = false
        internal var openTop = false
        internal var openBottom = false
        /** The scroll offset [openTop] and [openBottom] were seen at. */
        internal var openAt = 0f
        /** It stands on the screen while the content scrolls: [box] is where it was at the offset [fixedAt], and stays there. */
        var fixed = false; internal set
        internal var fixedAt = 0f
        /** It is in the [Row] that moves sideways. Its box is where it was when the row stood at [seenX], less [went]: what earlier gestures moved it. */
        internal var rides = false
        internal var seenX = 0f
        internal var went = 0f
        internal var openLeft = false
        internal var openRight = false
        internal var goneAt = Double.NaN
        /** On the screen at the last [frame]. */
        var left = 0f; internal set
        var top = 0f; internal set
        var right = 0f; internal set
        var bottom = 0f; internal set
        /** The photo goes on beyond the visible part there. */
        val cutTop get() = openTop
        val cutBottom get() = openBottom
        /** The row it lies in cuts it there. */
        var cutLeft = false; internal set
        var cutRight = false; internal set
        /** The cover is seen between these rows of the screen only: beyond them something hides the photo itself. */
        var from = NO_TOP; internal set
        var until = NO_BOTTOM; internal set
        /** 1 = opaque. Less only while a cover that is not needed any more fades out. */
        var alpha = 1f; internal set
        val leaving get() = !goneAt.isNaN()

        /** The scan whose look the cover wears: that of its first scan, until much more of its photo has come in. So its surface lies still on the photo. */
        var dress: C = cover; internal set
        /** Upper edge of the photo part that [dress] shows, on the screen. */
        var dressTop = 0f; internal set
        /** Where the left edge of [dress] and [former] was in their frames, on the screen now. */
        var dressLeft = 0f; internal set
        var formerLeft = 0f; internal set
        internal var dressX = 0f
        internal var formerX = 0f
        internal var dressY = 0f
        internal var dressH = 0
        /** What was there before still shows through this much, 1..0: the look [former], or in a new cover (null) the photo's own colours. The cover is opaque all along. */
        var before = 0f; internal set
        var former: C? = null; internal set
        var formerTop = 0f; internal set
        internal var formerY = 0f
        internal var dressedAt = Double.NaN
    }

    /** A scroller that moves sideways: [left], [right] on the screen, [top], [bottom] in content coordinates. */
    class Row(val left: Int, val top: Float, val right: Int, val bottom: Float)
    private var row: Row? = null
    /** A photo of this row was as wide as the row: they come in to the full width. */
    private var paged = false
    /** Its photos are covered all along: what comes in is covered too until a scan tells, as it was when such covers stood still. The outermost covers reach to its ends. */
    private var full = false
    private var first: Piece<C>? = null
    private var final: Piece<C>? = null
    /** A row is known whose covers go with it. */
    val slides get() = row != null

    private val list = ArrayList<Piece<C>>()
    /** Covers whose photos are off the screen, oldest first. */
    private val away = ArrayList<Piece<C>>()
    /** Height of the screen; 0 = nothing is remembered. */
    var screen = 0
    /** Frames are needed while the content moves although nothing is drawn. */
    val remembers get() = away.isNotEmpty()
    /** In drawing order: the leaving ones first. */
    val pieces: List<Piece<C>> get() = list
    private var lastAt = Double.NaN
    /** Where the app's own bars cut photos, y on the screen; -1 = not seen yet. */
    private var ceiling = -1
    private var floor = -1
    /** How far below its photo's true place each box of the last [put] came out, px: only photos that a scan of the still screen had measured whole. It is the error of the anchor alone. */
    val strayed = ArrayList<Float>()
    /** The same for the phone's bars, and for the list that scrolls. */
    private var barTop = NO_TOP
    private var barBottom = NO_BOTTOM
    private var listTop = NO_TOP
    private var listBottom = NO_BOTTOM

    /**
     * The covers of a scan whose frame was taken at scroll offset [anchor]. [wobble]: how far off a box may be only because the content was moving when it was measured, px;
     * 0 = the screen stood still and the boxes are exact. [soft]: covers that are not asked for again fade out, and looks change over. [melt]: a new cover starts with the
     * colours of its photo ([Piece.before]). [bars]: what the frame showed at the phone's bars, null = not known.
     * [x], [wobbleX]: the same as [anchor] and [wobble] for the row that moves sideways.
     */
    fun put(asks: List<Ask<C>>, anchor: Float, wobble: Float, now: Double, soft: Boolean, melt: Boolean = false, bars: ScreenBars.Seen? = null,
            x: Float = 0f, wobbleX: Float = 0f) {
        if (bars == null || !bars.plainTop) barTop = NO_TOP
        if (bars == null || !bars.plainBottom) barBottom = NO_BOTTOM
        if (now - lastAt > 50) lastAt = now      // no frames were drawn for a while: the way starts here
        for (p in list) settleAside(p, x)
        val free = list.toMutableList()
        val next = ArrayList<Piece<C>>()
        strayed.clear()
        for (a in asks.sortedByDescending { area(it.rect) }) {
            val still = free.firstOrNull { stands(it, a, anchor) }
            if (still != null) { free.remove(still); stand(still, a, anchor); next += still; continue }
            val box = floatArrayOf(a.rect[0].toFloat(), a.rect[1] + anchor, a.rect[2].toFloat(), a.rect[3] + anchor)
            val wob = if (a.still || !rowHas(box)) wobble else max(wobble, wobbleX)
            if (a.still) { next += Piece(a.cover, box, a.rect, anchor).also { wear(it, a, box[1], null, now, false); stand(it, a, anchor) }; continue }
            val old = free.filter { !it.fixed && same(it.box, box) }.maxByOrNull { overlap(it.box, box) }
            val p = if (old == null) Piece(a.cover, box, a.rect, anchor).also { it.doubt.fill(wob); wear(it, a, box[1], null, now, melt) } else {
                free.remove(old)
                if (a.rect[3] - a.rect[1] >= old.dressH * MORE) wear(old, a, box[1], old.dress, now, soft)
                learnBars(old, a.rect, anchor, wobble, bars)
                if (!near(old.seen, a.rect, SAME_PLACE_PX)) { old.seen = a.rect; old.seenAt = anchor }
                old.rest?.let { r -> val d = box[1] - r[1]; if (abs(d - (box[3] - r[3])) <= NOISE_PX) strayed += d }
                old.back = false
                old.also { it.cover = a.cover; it.goneAt = Double.NaN; it.alpha = 1f; settle(it, box, wob) }
            }
            p.openTop = a.openTop || ceiling >= 0 && abs(a.rect[1] - ceiling) <= BAR_PX
            p.openBottom = a.openBottom || floor >= 0 && abs(a.rect[3] - floor) <= BAR_PX
            p.openAt = anchor;
            val w = p.whole
            if (!p.openTop && !p.openBottom && (wob == 0f || w == null || box[3] - box[1] > w[3] - w[1] + NOISE_PX)) { p.whole = box.copyOf(); p.wholeAt = anchor }
            if (wob == 0f && !p.openTop && !p.openBottom) p.rest = box.copyOf()
            // Where something cuts the photo, the box says nothing about the photo.
            if (p.openTop) p.doubt[1] = UNKNOWN
            if (p.openBottom) p.doubt[3] = UNKNOWN
            next += p
        }
        // Not asked for again: gone under a new cover, or fading.
        val kept = keep(free, next, anchor, wobble)
        free.removeAll { it in kept || it in away }
        val left = if (!soft) emptyList() else free.filter { o -> o.fixed || next.none { same(it.box, o.box) } }
        for (o in left) if (!o.leaving) { o.goneAt = now; o.openTop = false; o.openBottom = false }
        list.clear(); list += left; list += kept; list += next
        for (p in next) p.seenX = x
        aboard()
    }

    /** One cover more, between two [put]s, whose frame was taken at [anchor]. False when its photo is covered already. */
    fun add(a: Ask<C>, anchor: Float, wobble: Float, now: Double, melt: Boolean = false, x: Float = 0f): Boolean {
        val box = floatArrayOf(a.rect[0].toFloat(), a.rect[1] + anchor, a.rect[2].toFloat(), a.rect[3] + anchor)
        if (list.any { !it.leaving && (same(it.box, box) || it.fixed && near(it.seen, a.rect, FIXED_PX)) } || row != null && rowHolds(box)) return false
        away.removeAll { same(it.box, box) }
        if (now - lastAt > 50) lastAt = now
        val p = Piece(a.cover, box, a.rect, anchor)
        p.doubt.fill(wobble); p.seenX = x; p.openAt = anchor
        wear(p, a, box[1], null, now, melt)
        p.openTop = a.openTop; p.openBottom = a.openBottom
        if (p.openTop) p.doubt[1] = UNKNOWN
        if (p.openBottom) p.doubt[3] = UNKNOWN
        list += p
        return true
    }

    /**
     * Which of [free], the covers that a scan did not ask for, stay all the same. Those off the screen of its frame go to [away]: the scan says nothing about them. In a fast scroll the finder
     * misses photos that are blurred or not painted yet, so a cover that was there stays until a slower look.
     */
    private fun keep(free: List<Piece<C>>, next: List<Piece<C>>, anchor: Float, wobble: Float): List<Piece<C>> {
        if (screen <= 0) return emptyList()
        away.removeAll { o -> next.any { same(it.box, o.box) } }
        val fast = wobble > FAST_WOBBLE_PX
        val known = free.filter { !it.fixed && !it.leaving && !it.forgotten && it.went == 0f && !it.rides && next.none { n -> same(n.box, it.box) } }
        // Nothing of what should be on the screen is there any more, at rest: another page, with other photos at these places.
        if (!fast && known.any { seenPart(it, anchor) > HALF } && next.none { it in list }) { away.clear(); return emptyList() }
        val stay = ArrayList<Piece<C>>()
        for (p in known) {
            val part = seenPart(p, anchor)
            if (part <= 0f) {
                val w = p.whole
                if (w != null) { w.copyInto(p.box); w.copyInto(p.shown); p.doubt.fill(0f)
                    // So near the end of the screen an app's bar may have cut it.
                    p.openAt = p.wholeAt
                    p.openTop = w[1] - p.wholeAt < screen * BARS; p.openBottom = w[3] - p.wholeAt > screen * (1 - BARS)
                }
                p.back = false; away += p
            }
            // At the ends of the screen the app's own bars hide the photo. At rest its cover would lie over the bar (Chrome's address bar, Redmi): out of sight until the content moves.
            else if (min(p.box[3] - anchor, screen * (1 - BARS)) <= max(p.box[1] - anchor, screen * BARS)) { if (wobble > 0f) stay += p else { p.back = false; p.hidden = anchor; away += p } }
            else if (fast || part < SLIVER) stay += p
        }
        while (away.size > MOST_AWAY) away.removeAt(0)
        return stay
    }

    /** Share of [p]'s height that is on the screen at the scroll offset [y]. */
    private fun seenPart(p: Piece<C>, y: Float): Float = max(0f, min(p.box[3] - y, screen.toFloat()) - max(p.box[1] - y, 0f)) / max(1f, p.box[3] - p.box[1])

    /** How much more of a photo that was cut has come in since, at the offset [y]: up to the height photos have. */
    private fun below(p: Piece<C>, y: Float): Float = if (p.openBottom && y > p.openAt) min(y - p.openAt, room(p)) else 0f
    private fun above(p: Piece<C>, y: Float): Float = if (p.openTop && y < p.openAt) min(p.openAt - y, room(p)) else 0f
    private fun room(p: Piece<C>) = max(0f, (p.box[2] - p.box[0]) * TALLEST - (p.box[3] - p.box[1]))

    /** Another page may be there now: nothing comes back from before. */
    fun forgetAway() { away.clear(); list.removeAll { it.back } }

    /** The user opened these, or they were a mistake: they go with the next [put], and do not come back. */
    fun forget(which: (C) -> Boolean) {
        away.removeAll { which(it.cover) }
        for (p in list) p.forgotten = which(p.cover)
    }

    /** The sideways way of [p] until the row stood at [x] goes into its box. */
    private fun settleAside(p: Piece<C>, x: Float) {
        val s = aside(p, x)
        p.went = 0f; p.seenX = x
        if (s == 0f) return
        p.box[0] -= s; p.box[2] -= s; p.shown[0] -= s; p.shown[2] -= s; p.dressX -= s; p.formerX -= s
    }

    /** How far [p] is to the left of where the last [put] had it, when the row stands at [x]. */
    fun aside(p: Piece<C>, x: Float): Float = p.went + if (p.rides) x - p.seenX else 0f

    /**
     * Another gesture moves something sideways: [r], or null as long as its bounds are not known. What the last one moved stays where it is. [x]: the offset before this gesture.
     * False: there are covers, and none is in [r], so there is nothing to follow.
     */
    fun slide(r: Row?, x: Float): Boolean {
        if (row != null || r == null) {
            for (p in list) { p.went = aside(p, x); p.seenX = x; p.rides = false }
        }
        row = r
        paged = false
        aboard()
        if (list.isNotEmpty() && list.none { rowHolds(it.box) }) row = null
        return row != null
    }

    /** Which covers go with the row. One as wide as the row stays, as it always did: it hides whatever slides in under it until a scan tells. */
    private fun aboard() {
        val r = row
        if (r != null && list.any { !it.fixed && rowHolds(it.box) && !rowHas(it.box) }) paged = true
        for (p in list) {
            p.rides = r != null && !p.fixed && rowHas(p.box)
            if (!p.rides) { p.cutLeft = false; p.cutRight = false }
            p.openLeft = p.rides && p.box[0] <= r!!.left + SIDE_EDGE_PX
            p.openRight = p.rides && p.box[2] >= r!!.right - SIDE_EDGE_PX
        }
        val riding = list.filter { it.rides && !it.leaving }
        full = r != null && riding.size > 1 && riding.sumOf { (min(it.box[2], r.right.toFloat()) - max(it.box[0], r.left.toFloat())).toDouble() } >= (r.right - r.left) * FULL_ROW
        first = if (full) riding.minByOrNull { it.box[0] } else null
        final = if (full) riding.maxByOrNull { it.box[2] } else null
    }

    private fun rowHas(b: FloatArray): Boolean {
        val r = row ?: return false
        return b[2] - b[0] < (r.right - r.left) * WHOLE_ROW && rowHolds(b)
    }

    private fun rowHolds(b: FloatArray): Boolean {
        val r = row ?: return false
        return min(b[3], r.bottom) - max(b[1], r.top) >= (b[3] - b[1]) * IN_ROW
    }

    /** The same screen was seen again, at rest: the boxes were right, and need no room any more. */
    fun confirm() { list.removeAll { it.back }; for (p in list) for (i in 0..3) if (p.doubt[i] < UNKNOWN) p.doubt[i] = 0f }

    /** Everything goes at once: the screen is another one. */
    fun clear() {
        row = null; away.clear()
        list.clear(); lastAt = Double.NaN; ceiling = -1; floor = -1
        barTop = NO_TOP; barBottom = NO_BOTTOM
        within(NO_TOP, NO_BOTTOM)
    }

    /** The list that scrolls has these bounds on the screen: a photo that was found inside them is not seen outside. Without arguments: not known any more. */
    fun within(top: Int = NO_TOP, bottom: Int = NO_BOTTOM) { listTop = top; listBottom = bottom }

    /** [p] takes the look of this scan; [y]: where its photo begins, content coordinates. */
    private fun wear(p: Piece<C>, a: Ask<C>, y: Float, former: C?, now: Double, soft: Boolean) {
        p.former = former; p.formerY = p.dressY; p.formerX = p.dressX
        p.dress = a.cover; p.dressY = y; p.dressX = a.rect[0].toFloat(); p.dressH = a.rect[3] - a.rect[1]
        p.before = if (soft) 1f else 0f
        p.dressedAt = if (soft) now else Double.NaN
    }

    /** The better of two measurements, edge by edge: the new one if it is at least as exact, or if it is farther away than both can be wrong (more of the photo came in). */
    private fun settle(p: Piece<C>, seen: FloatArray, wobble: Float) {
        for (i in 0..3) {
            val d = abs(seen[i] - p.box[i])
            if (d <= STILL_PX && p.doubt[i] <= wobble) continue
            if (wobble > p.doubt[i] && d <= wobble + p.doubt[i] + NOISE_PX) continue
            p.box[i] = seen[i]; p.doubt[i] = wobble
        }
    }

    /** [a] is where [p] was on the screen although the content went on, and it is the same picture: it does not scroll. */
    private fun stands(p: Piece<C>, a: Ask<C>, anchor: Float): Boolean =
        if (p.fixed) near(p.seen, a.rect, FIXED_PX) else abs(anchor - p.seenAt) >= WENT_ON_PX && near(p.seen, a.rect, SAME_PLACE_PX) && alike(p.cover, a.cover)

    private fun stand(p: Piece<C>, a: Ask<C>, anchor: Float) {
        p.cover = a.cover; p.goneAt = Double.NaN; p.alpha = 1f
        p.fixed = true; p.fixedAt = anchor
        p.seen = a.rect; p.seenAt = anchor
        // A cut edge only says that there is no corner: such a cover does not grow.
        p.openTop = a.still && a.openTop; p.openBottom = a.still && a.openBottom; p.doubt.fill(0f)
        for (i in 0..3) { p.box[i] = a.rect[i] + if (i % 2 == 1) anchor else 0f; p.shown[i] = p.box[i] }
        p.dressY = p.box[1]; p.formerY = p.box[1]
        p.dressX = p.box[0]; p.formerX = p.box[0]
    }

    /** One edge of a photo stayed at its place on the screen while the other went with the content: a bar cuts it there. */
    private fun learnBars(p: Piece<C>, rect: IntArray, anchor: Float, wobble: Float, bars: ScreenBars.Seen?) {
        val went = anchor - p.seenAt
        if (abs(went) < BAR_WENT_PX) return
        val tol = wobble + NOISE_PX
        val topWent = abs(p.seen[1] - went - rect[1]) <= tol; val bottomWent = abs(p.seen[3] - went - rect[3]) <= tol
        if (topWent && abs(p.seen[3] - rect[3]) <= BAR_PX) {
            floor = rect[3]
            if (bars != null && bars.plainBottom && abs(floor - bars.bottom) <= BAR_PX) barBottom = bars.bottom     // it goes on there, and is not to be seen
        }
        if (bottomWent && abs(p.seen[1] - rect[1]) <= BAR_PX) {
            ceiling = rect[1]
            if (bars != null && bars.plainTop && abs(ceiling - bars.top) <= BAR_PX) barTop = bars.top
        }
    }

    /** Places every cover on the screen for the frame at [now]. True while something is still on its way. [side]: the way of the row. */
    fun frame(now: Double, glide: CoverGlide, side: CoverGlide? = null): Boolean {
        val dt = if (lastAt.isNaN()) 0.0 else (now - lastAt).coerceIn(0.0, 100.0)
        lastAt = now
        val step = 1 - exp(-dt / CoverGlide.EASE_MS).toFloat()
        var busy = false
        if (away.isNotEmpty()) {
            val i = away.iterator()
            while (i.hasNext()) { val p = i.next(); val y = glide.middle; if (!p.hidden.isNaN() && abs(y - p.hidden) < HIDDEN_PX) continue; if (p.box[3] + below(p, y) > y && p.box[1] - above(p, y) < y + screen) { i.remove(); p.back = true; p.hidden = Float.NaN; list.add(0, p) } }
        }
        val r = row
        val rowPhoto = if (r == null) 0f else list.filter { it.rides && !it.openLeft && !it.openRight }.maxOfOrNull { it.box[2] - it.box[0] } ?: 0f
        val it = list.iterator()
        while (it.hasNext()) {
            val p = it.next()
            for (i in 0..3) {
                // A box that was measured while the content moved may be off: it gets room until a more exact one comes. A cut edge needs none, it lies where the screen ends.
                val spare = if (i % 2 == 1 && !p.leaving && p.doubt[i] < UNKNOWN) p.doubt[i] * ROOM else 0f
                val to = if (i < 2) p.box[i] - spare else p.box[i] + spare
                val d = to - p.shown[i]
                // Outwards at once, inwards softly.
                if (if (i < 2) d < DONE_PX else d > -DONE_PX) p.shown[i] = to else { p.shown[i] += d * step; busy = true }
            }
            if (p.leaving) {
                p.alpha = (1 - (now - p.goneAt) / FADE_MS).toFloat()
                if (p.alpha <= 0f) { it.remove(); continue }
                busy = true
            }
            if (!p.dressedAt.isNaN()) {
                val t = ((now - p.dressedAt) / SETTLE_MS).toFloat().coerceIn(0f, 1f)
                p.before = 1 - t * t * (3 - 2 * t)
                if (t < 1) busy = true else { p.dressedAt = Double.NaN; p.former = null }
            }
            val offset = if (p.fixed) p.fixedAt else glide.middle
            p.dressTop = p.dressY - offset; p.formerTop = p.formerY - offset
            val mid = aside(p, side?.middle ?: p.seenX)
            p.dressLeft = p.dressX - mid; p.formerLeft = p.formerX - mid
            p.left = p.shown[0] - aside(p, side?.top ?: p.seenX); p.right = p.shown[2] - aside(p, side?.bottom ?: p.seenX)
            if (p.rides && r != null) {
                // The rest of a photo that the row's end cut comes in: as wide as the row if one was, as its neighbours, or as it is high.
                val w = p.box[2] - p.box[0]
                val room = max(0f, min(if (paged) UNKNOWN else if (rowPhoto > 0) rowPhoto else p.box[3] - p.box[1], (r.right - r.left).toFloat()) - w)
                if (p.openRight && mid > 0) p.right += min(mid, room)
                if (p.openLeft && mid < 0) p.left -= min(-mid, room)
                if (p === final && mid > 0) p.right = max(p.right, r.right.toFloat())
                if (p === first && mid < 0) p.left = min(p.left, r.left.toFloat())
                p.cutLeft = p.left < r.left; p.cutRight = p.right > r.right
                p.left = max(p.left, r.left.toFloat()); p.right = min(p.right, r.right.toFloat())
            }
            p.from = NO_TOP; p.until = NO_BOTTOM
            if (p.fixed) {
                p.top = p.shown[1] - p.fixedAt; p.bottom = p.shown[3] - p.fixedAt
                continue
            }
            // More of a photo that was cut has come in since: it is covered too.
            p.top = p.shown[1] - above(p, glide.middle) - glide.top
            p.bottom = p.shown[3] + below(p, glide.middle) - glide.bottom
            val inList = p.seen[1] >= listTop - BAR_PX && p.seen[3] <= listBottom + BAR_PX
            p.from = if (inList) max(barTop, listTop) else barTop
            p.until = if (inList) min(barBottom, listBottom) else barBottom
        }
        return busy
    }

    companion object {
        /** An edge that is off by this is where it was. */
        private const val STILL_PX = 2f
        /** The finder puts the edge of the same photo a few px to and fro. */
        private const val NOISE_PX = 6f
        private const val UNKNOWN = 1e9f
        /** This share of what a box may be off is covered around it. */
        private const val ROOM = 0.3f
        private const val DONE_PX = 0.5f
        /** [put]'s wobble above this, px: the content went by faster than ~1.7 px/ms. */
        private const val FAST_WOBBLE_PX = 40f
        private const val HALF = 0.5f
        /** So little of a photo in sight that the finder may pass over it. */
        private const val SLIVER = 0.25f
        private const val MOST_AWAY = 80
        /** An app's bar takes up to this share of the screen's height. */
        private const val BARS = 0.12f
        /** The content moved by more than this: not at rest any more. */
        private const val HIDDEN_PX = 8f
        /** A cover that a scan took back is gone after this. */
        const val FADE_MS = 140.0
        /** A new look is all that shows after this. */
        const val SETTLE_MS = 220.0
        /** ... and is taken when this much more of the photo is seen. */
        private const val MORE = 1.25f
        /** Height of a photo that is still coming in, as a share of its width, at most: the 4:5 of the feeds. */
        private const val TALLEST = 1.25f

        /** A bar's edge is sharp: a photo is cut there at the same row every time. */
        private const val BAR_PX = 3
        /** ... seen when the content went on by this much between two scans. */
        private const val BAR_WENT_PX = 24f
        /** A picture that is still here after the content went on by [WENT_ON_PX] does not scroll. */
        private const val WENT_ON_PX = 64f
        private const val SAME_PLACE_PX = 8
        private const val FIXED_PX = 14

        /** A cover this wide, as a share of its row, does not go along with it. */
        private const val WHOLE_ROW = 0.85f
        /** Covers over this share of a row's length: all its photos are covered, the rest is the gaps. */
        private const val FULL_ROW = 0.8f
        /** ... and one of which less than this share of the height is in the row does not belong to it. */
        private const val IN_ROW = 0.8f
        /** A photo that ends this near to the row's end is cut there. */
        private const val SIDE_EDGE_PX = 12

        /** Nothing known hides anything: rows no screen has. */
        const val NO_TOP = -100_000
        const val NO_BOTTOM = 100_000

        private fun area(r: IntArray) = (r[2] - r[0]).toLong() * (r[3] - r[1])
        private fun near(a: IntArray, b: IntArray, tol: Int) = (0..3).all { abs(a[it] - b[it]) <= tol }
        private fun overlap(a: FloatArray, b: FloatArray): Float =
            max(0f, min(a[2], b[2]) - max(a[0], b[0])) * max(0f, min(a[3], b[3]) - max(a[1], b[1]))
        private fun size(a: FloatArray) = (a[2] - a[0]) * (a[3] - a[1])
        /** The same photo, give or take the finder's cut ([CoverHold.samePhoto], here with fractions of a pixel). */
        private fun same(a: FloatArray, b: FloatArray): Boolean = 2 * overlap(a, b) >= min(size(a), size(b)) && overlap(a, b) > 0
    }
}
