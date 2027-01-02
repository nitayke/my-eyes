package app.filterspike

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.RectF
import android.os.Build
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.view.WindowManager.LayoutParams as LP
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.roundToInt

/**
 * Three TYPE_ACCESSIBILITY_OVERLAY windows. Accessibility overlays are trusted windows,
 * so touches pass through them even when they are opaque (unlike TYPE_APPLICATION_OVERLAY
 * on Android 12+).
 *
 * - rects: the covers over photos (opaque). Never touchable. While the content moves they are placed anew for every frame
 *   ([CoverGlide], [CoverBoard]); when it stands nothing runs.
 * - veil: one fixed full-screen opaque "curtain" shown while the screen moves, in the app's
 *   calm theme color (follows light/dark), with a short fade. Replaced the frosted blur-behind,
 *   which looked washed-out and broken (user, 3 Dec 2026).
 * - touch: a 1x1 window with FLAG_WATCH_OUTSIDE_TOUCH that reports finger-down anywhere
 *   (ACTION_OUTSIDE, no coordinates) before the first scroll event arrives.
 * - reveal buttons (tap to reveal, spec 2.3.4): a few small touchable windows, one per big cover,
 *   in its bottom-left corner. Only they take touches; the rest of every cover stays pass-through,
 *   so scrolling and tapping the app work as before. They appear only once the screen is still
 *   ([BUTTON_DELAY_MS] after the last move) and vanish on any motion, so they never move with the
 *   content (no per-frame window moves) and do not clutter scrolling. Sure nudity needs a
 *   [HOLD_MS] press. A revealed photo stays uncovered with a small "cover again" button: by its place while
 *   it is on screen (tracked scrolling; [clearRects] forgets the place), and by what it looks like
 *   ([RevealedPhotos]) on the next visits, until the screen goes off.
 *
 * Main thread only.
 */
class Overlay(
    private val context: Context,
    /** Where the app's content is, between two scroll events too ([ScrollTracker.path]). */
    private val path: ScrollPath,
    /** The same for a row that moves sideways ([CoverBoard.slide]). */
    private val side: SideScroll,
    /** The app on screen now, for the opt-in metrics' per-app split ([ReportApps]; any other app is "other"). */
    private val pkgNow: () -> String = { "" },
    /** User tapped the mail-report button next to "cover again" on a revealed photo. */
    private val onReport: ((CoverRect, Rect) -> Unit)? = null,
    private val onTouchDown: () -> Unit,
) {

    private val wm = context.getSystemService(WindowManager::class.java)
    private val density = context.resources.displayMetrics.density
    private val main = android.os.Handler(android.os.Looper.getMainLooper())

    /** Every cover of the last scan, revealed ones included (the view draws the others), and the scroll offset its frame was taken at. */
    private var covers: List<CoverRect> = emptyList()
    private var anchorY = 0f
    /** How far off the boxes may be only because the content moved when they were measured ([ScrollPath.wobble]). */
    private var wobble = 0f
    private var anchorX = 0f
    private var wobbleX = 0f
    private var bars: ScreenBars.Seen? = null
    /** When the bounds of the list that scrolls were measured ([within]). */
    private var listAt = 0.0
    /** The covers as they are drawn: the same ones from scan to scan, at their place on this frame. */
    private val board = CoverBoard<CoverRect> { a, b -> a.print != null && b.print != null && RevealedPhotos.sameScene(a.print, b.print) }
    private val glide = CoverGlide(path)
    private val sideGlide = CoverGlide(side.path)
    private var ticking = false
    private val tick = android.view.Choreographer.FrameCallback { ns -> ticking = false; step(ns / 1e6) }
    /** Covers that are not needed any more fade out. Not where a screenshot shows our own covers ([OwnCovers]): half a cover in it would be taken for a photo. */
    var fades = true
    /** The user's choice ([Prefs.blurCovers]): covers are soft clouds of the photo's colours, not a plain surface. */
    var blurred: Boolean
        get() = rectView.blurred
        set(v) { rectView.blurred = v }
    /** A photo the user opened: its place in content coordinates (the cover rect shifted by the anchor it was measured at), and what it looked like. */
    private class Revealed(val at: RectF, val print: RevealedPhotos.Print?)
    private val revealed = ArrayList<Revealed>()
    /** The same photos by what they look like, for the next visits. The service clears it when the screen goes off. */
    val opened = RevealedPhotos()
    private val buttonPx = (BUTTON_DP * density).toInt()
    private val buttons = List(MAX_BUTTONS) { RevealButton(context, ::onButton, ::onButtonDown) }
    private val buttonParams = List(MAX_BUTTONS) { makeButtonParams() }
    /** Mail-report buttons: shown only next to "cover again" on an already-revealed photo (never on sure nudity). */
    private val reportButtons = List(MAX_BUTTONS) { ReportButton(context, ::onReportButton, ::onButtonDown) }
    private val reportButtonParams = List(MAX_BUTTONS) { makeButtonParams() }
    private fun makeButtonParams() = LP(
        buttonPx, buttonPx, LP.TYPE_ACCESSIBILITY_OVERLAY,
        LP.FLAG_NOT_FOCUSABLE or LP.FLAG_LAYOUT_IN_SCREEN or LP.FLAG_LAYOUT_NO_LIMITS or LP.FLAG_NOT_TOUCHABLE,
        PixelFormat.TRANSLUCENT,
    ).apply {
        gravity = Gravity.TOP or Gravity.START
        fitInsetsTypes = 0
        layoutInDisplayCutoutMode = LP.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
    }
    private var buttonsShown = false
    private var eyeExplained = false
    /** `exp.txt` `eyes=0`: turns eye buttons off for A/B jank testing on the phone. */
    private val eyesAllowed = Exp.int("eyes", 1) == 1
    private var lastScrollMoveAt = 0L
    private var continuousScroll = false
    /** Our own reveal buttons were pressed: that finger-down is not a motion of the app. */
    private var ownTouchAt = 0L
    private val placeButtonsRunnable = Runnable { placeButtons() }

    private val rectView = RectView(context)
    private val veilView = CurtainView(context)
    private val touchView = View(context)
    /** Short notice at the top ("skipped: revealing clothing (92%)"), above the curtain. */
    private val noticeView = android.widget.TextView(context).apply {
        setTextColor(Color.WHITE)
        textSize = 14f
        textDirection = View.TEXT_DIRECTION_FIRST_STRONG_RTL
        val p = (10 * density).toInt()
        setPadding(2 * p, p, 2 * p, p)
        background = android.graphics.drawable.GradientDrawable().apply {
            cornerRadius = 20 * density; setColor(Color.argb(200, 24, 28, 26))
        }
        visibility = View.GONE
    }
    private val noticeParams = LP(
        LP.WRAP_CONTENT, LP.WRAP_CONTENT, LP.TYPE_ACCESSIBILITY_OVERLAY,
        LP.FLAG_NOT_FOCUSABLE or LP.FLAG_NOT_TOUCHABLE or LP.FLAG_LAYOUT_IN_SCREEN,
        PixelFormat.TRANSLUCENT
    ).apply {
        gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
        y = (64 * density).toInt()
    }
    private val hideNotice = Runnable {
        noticeView.animate().alpha(0f).setDuration(FADE_OUT_MS)
            .withEndAction { noticeView.visibility = View.GONE }.start()
    }

    private val rectParams = fullScreenParams(LP.FLAG_NOT_TOUCHABLE)
    private val veilParams = fullScreenParams(LP.FLAG_NOT_TOUCHABLE)
    private val touchParams = LP(
        1, 1, LP.TYPE_ACCESSIBILITY_OVERLAY,
        LP.FLAG_NOT_FOCUSABLE or LP.FLAG_NOT_TOUCH_MODAL or LP.FLAG_WATCH_OUTSIDE_TOUCH,
        PixelFormat.TRANSLUCENT
    ).apply { gravity = Gravity.TOP or Gravity.START }

    private var attached = false
    var veilShown = false
        private set
    var showLabels = true
    var touchEnabled = true

    /** The user's switch for the eye button ([Prefs.revealButton]). Turned off: photos shown before are covered again. */
    var revealEnabled = true
        set(v) {
            if (field == v) return
            field = v
            if (v) { scheduleButtons(); return }
            hideButtons()
            opened.clear()
            revealed.clear()
            applyRevealed()
        }

    val currentRects: List<CoverRect> get() = covers

    /** Where the keyboard is ([Keyboard]): covers are not drawn over it, and no eye takes the touches of its keys. */
    var keyboard: List<IntArray> = emptyList()
        set(v) {
            if (Keyboard.same(field, v)) return
            field = v
            rectView.keyboard = v
            if (buttonsShown) placeButtons() else scheduleButtons()
        }

    init {
        veilView.visibility = View.INVISIBLE
        rectView.visibility = View.GONE
        @SuppressLint("ClickableViewAccessibility")
        touchView.setOnTouchListener { _, e ->
            val down = e.actionMasked == MotionEvent.ACTION_OUTSIDE || e.actionMasked == MotionEvent.ACTION_DOWN
            if (down) side.path.held(e.eventTime.toDouble())
            if (down) path.held(e.eventTime.toDouble())   // a finger stops a running fling, and with it the covers
            if (touchEnabled && down) {
                // A press on a reveal button reaches this window too (as ACTION_OUTSIDE), in either
                // order: wait a moment and drop it if it was ours, so revealing never raises the
                // veil or clears the covers (untracked devices).
                main.postDelayed({
                    if (android.os.SystemClock.uptimeMillis() - ownTouchAt > OWN_TOUCH_MS) onTouchDown()
                }, OWN_TOUCH_WAIT_MS)
            }
            false
        }
    }

    fun attach() {
        if (attached) return
        val added = ArrayList<View>()
        fun add(v: View, p: LP) { wm.addView(v, p); added += v }
        try {
            add(rectView, rectParams)
            for (i in buttons.indices) { buttons[i].visibility = View.GONE; add(buttons[i], buttonParams[i]) }
            for (i in reportButtons.indices) { reportButtons[i].visibility = View.GONE; add(reportButtons[i], reportButtonParams[i]) }
            add(veilView, veilParams)   // added after rects and buttons, so it sits above them
            add(touchView, touchParams)
            add(noticeView, noticeParams)   // last: above the curtain
            attached = true
        } catch (e: android.view.WindowManager.BadTokenException) {
            // The service was switched off before its connection arrived (right after an install, Redmi, 1 Jan 2027): it crashed here. Android connects again when it is on.
            android.util.Log.e("Overlay", "attach", e)
            added.forEach { v -> runCatching { wm.removeViewImmediate(v) } }
        }
    }

    /** Shows [text] at the top for [ms], then fades it out. */
    fun showNotice(text: String, ms: Long = NOTICE_MS) {
        if (!attached) return
        noticeView.removeCallbacks(hideNotice)
        noticeView.animate().cancel()
        noticeView.text = text
        if (noticeView.visibility != View.VISIBLE) { noticeView.alpha = 0f; noticeView.visibility = View.VISIBLE }
        noticeView.animate().alpha(1f).setDuration(FADE_IN_MS).start()
        noticeView.postDelayed(hideNotice, ms)
    }

    /** Removes every window, e.g. inside banking apps (tapjacking protection). */
    fun detach() {
        if (!attached) return
        runCatching { wm.removeView(rectView) }
        hideButtons()
        main.removeCallbacks(placeButtonsRunnable)
        for (b in buttons) runCatching { wm.removeView(b) }
        for (rb in reportButtons) runCatching { wm.removeView(rb) }
        revealed.clear()
        covers = emptyList()
        FlavorHooks.onCoversCleared()
        runCatching { wm.removeView(veilView) }
        runCatching { wm.removeView(touchView) }
        noticeView.removeCallbacks(hideNotice)
        noticeView.visibility = View.GONE
        runCatching { wm.removeView(noticeView) }
        attached = false
        veilShown = false
        veilView.animate().cancel()
        board.clear()
        refresh()
    }

    val isAttached get() = attached

    /**
     * The covers of a scan. [anchorY]: the content's offset in the frame they were found in ([ScrollPath.offset]); they are drawn shifted by how far it went since.
     * [wobble]: how far off they may be because it was moving then. [bars]: what the frame showed at the phone's bars. [frameAt]: when the frame was taken (uptimeMillis).
     */
    fun setRects(rects: List<CoverRect>, anchorY: Float = this.anchorY, wobble: Float = 0f, bars: ScreenBars.Seen? = null, frameAt: Double = Double.MAX_VALUE) {
        rectView.showLabels = showLabels
        covers = rects
        this.anchorY = anchorY
        this.wobble = wobble
        this.bars = bars
        val now = android.os.SystemClock.uptimeMillis().toDouble()
        val at = minOf(frameAt, now)
        this.frameAt = at
        anchorX = side.path.offset(at, now)
        wobbleX = if (at < now) side.path.wobble(at, now) else 0f
        if (listAt < frameAt) board.within()      // the list may have another size by now; the next event tells
        followRevealed()
        applyRevealed()
        // Still screen with buttons up (a content rescan): update them in place, no blink.
        if (buttonsShown) placeButtons() else scheduleButtons()
    }

    /**
     * Covers that a scan has ready before its end; what is there stays as it is, and [setRects] follows. Like there, [anchorY], [wobble] and [frameAt] are those of the scan's frame.
     * Returns the ones that were new: not covered yet, and not opened by the user.
     */
    fun add(rects: List<CoverRect>, anchorY: Float, wobble: Float, frameAt: Double): List<CoverRect> {
        val now = android.os.SystemClock.uptimeMillis().toDouble()
        val x = side.path.offset(minOf(frameAt, now), now)
        val soft = fades && Motion.enabled
        if (board.pieces.isEmpty()) glide.start(now)
        val new = ArrayList<CoverRect>()
        for (c in rects) {
            val at = RectF(c.rect).apply { offset(0f, anchorY) }
            if (revealed.any { iou(it.at, at) >= REVEAL_IOU } || c.print?.let(opened::has) == true) continue
            // [covers] are all in the coordinates of one frame.
            val here = c.copy(rect = Rect(c.rect).apply { offset(0, (anchorY - this@Overlay.anchorY).roundToInt()) })
            val ask = CoverBoard.Ask(here, intArrayOf(c.rect.left, c.rect.top, c.rect.right, c.rect.bottom), c.openTop, c.openBottom)
            if (!board.add(ask, anchorY, wobble, now, melt = soft && !blurred, x = x)) continue
            covers = covers + here; new += c
        }
        if (new.isEmpty()) return new
        step(now)
        return new
    }

    /** The content jumped farther than a hand scrolls: what was off the screen is not where it was. */
    fun forgetAway() = board.forgetAway()

    private var frameAt = 0.0
    /** Covers off the screen come back with their photos ([CoverBoard.screen]). Not with a display capture: a scan could not see that one is a mistake. */
    var remembers = false
    /** What [keepOnly] took off last. */
    private var gone: List<CoverRect> = emptyList()

    /** Takes off the covers that are not in [left], a part of [currentRects]; the others stay exactly where they are. */
    fun keepOnly(left: List<CoverRect>) {
        if (left.size == covers.size) return
        gone = covers.filter { c -> left.none { it === c } }
        covers = left
        applyRevealed()
        if (buttonsShown) placeButtons() else scheduleButtons()
    }

    /** A scan saw the very screen the covers were measured on, at rest: they need no room for a mistake any more. */
    fun confirm() {
        if (wobble == 0f && wobbleX == 0f && board.pieces.none { it.back }) return
        wobble = 0f; wobbleX = 0f
        board.confirm()
        step(android.os.SystemClock.uptimeMillis().toDouble())
    }

    /** The covers on screen now (revealed ones too), in the screen coordinates of a frame captured at scroll offset [anchorY], at [frameAt] (uptimeMillis). */
    fun coversAt(anchorY: Float, frameAt: Double): List<IntArray> {
        val x = side.path.offset(frameAt, android.os.SystemClock.uptimeMillis().toDouble())
        return covers.map { coverAtWithX(it, anchorY, x) }
    }

    /** One cover [c] in the screen coordinates of a frame captured at scroll offset [anchorY] and [frameAt] (respecting [CoverBoard.Piece.fixed] and sideways [shiftX]). */
    fun coverAt(c: CoverRect, anchorY: Float, frameAt: Double): IntArray {
        val x = side.path.offset(frameAt, android.os.SystemClock.uptimeMillis().toDouble())
        return coverAtWithX(c, anchorY, x)
    }

    private fun coverAtWithX(c: CoverRect, anchorY: Float, x: Float): IntArray {
        val dy = shift(c, anchorY); val dx = shiftX(c, x)
        return intArrayOf(c.rect.left + dx, c.rect.top + dy, c.rect.right + dx, c.rect.bottom + dy)
    }

    /** The same sideways, when its row stands at [x]. */
    private fun shiftX(c: CoverRect, x: Float): Int = board.pieces.firstOrNull { it.cover === c }?.let { -board.aside(it, x).roundToInt() } ?: 0

    /** How far cover [c] is from where it was measured, when the content's offset is [offset]. */
    private fun shift(c: CoverRect, offset: Float): Int = if (board.pieces.any { it.fixed && it.cover === c }) 0 else (anchorY - offset).toInt()

    /** A photo that was opened while a part of it was still outside the screen: now that more of it is seen, that is the place and the look to remember. */
    private fun followRevealed() {
        for (i in revealed.indices) {
            val was = revealed[i].at.let { floatArrayOf(it.left, it.top, it.right, it.bottom) }
            val c = covers.firstOrNull { c -> RevealedPhotos.isMoreOf(was, contentRect(c).let { floatArrayOf(it.left, it.top, it.right, it.bottom) }) } ?: continue
            revealed[i] = Revealed(contentRect(c), c.print)
            c.print?.let(opened::add)
        }
    }

    /** Draws every cover except the revealed ones. */
    private fun applyRevealed() {
        val shown = if (revealed.isEmpty() && opened.isEmpty) covers else covers.filterNot { isRevealed(it) }
        val now = android.os.SystemClock.uptimeMillis().toDouble()
        val soft = fades && Motion.enabled
        if (board.pieces.isEmpty()) glide.start(now)
        board.screen = if (remembers) wm.maximumWindowMetrics.bounds.height() else 0
        board.forget { c -> c.print?.let(opened::has) == true || gone.any { it === c } || covers.any { it === c } && shown.none { it === c } }
        board.put(shown.map { CoverBoard.Ask(it, intArrayOf(it.rect.left, it.rect.top, it.rect.right, it.rect.bottom), it.openTop, it.openBottom, still = it.behind) },
            anchorY, wobble, now, soft = soft, melt = soft && !blurred, bars = bars, x = anchorX, wobbleX = wobbleX)
        if (BuildConfig.DEBUG_TOOLS && board.strayed.isNotEmpty() && wobble > 0f)
            android.util.Log.d("Anchor", "off=${board.strayed.joinToString(",") { it.roundToInt().toString() }} v=${"%.3f".format(java.util.Locale.US, path.speedAt(frameAt, now))} " +
                "frame=${frameAt.toLong()} now=${now.toLong()} last=${path.lastAt.toLong()} lead=${path.lead.toInt()}")
        // Placed at once, and again on the next frame if anything moves: a cover is never drawn at an old place.
        step(now)
    }

    /** One frame of the covers' way. Asks for the next one only while something is on its way: nothing runs over a still screen. */
    private fun step(now: Double) {
        val gliding = glide.frame(now)
        val sliding = board.slides && sideGlide.frame(now)
        val busy = board.frame(now, glide, if (board.slides) sideGlide else null)
        refresh()
        if ((gliding || sliding || busy) && (rectView.visibility == View.VISIBLE || board.remembers && !rectView.peek) && !ticking) {
            ticking = true
            android.view.Choreographer.getInstance().postFrameCallback(tick)
        }
    }

    private fun contentRect(c: CoverRect) = RectF(c.rect).apply { offset(0f, anchorY) }

    private fun isRevealed(c: CoverRect): Boolean {
        val k = contentRect(c)
        return revealed.any { iou(it.at, k) >= REVEAL_IOU } || c.print?.let(opened::has) == true
    }

    /** The content went on ([path] has the new offset): the covers go with it, from the next frame on. */
    fun onMoved() {
        val now = android.os.SystemClock.uptimeMillis()
        // A new scroll swipe starting shortly after the previous swipe settled/paused: keep eye buttons hidden longer so
        // WindowManager layout updates do not fire between consecutive swipes (29 Dec 2026 carousel/feed jank).
        if (now - lastScrollMoveAt in (ScrollPath.NEXT_MS.toLong() + 1)..CONTINUOUS_SCROLL_WINDOW_MS) {
            continuousScroll = true
        } else if (now - lastScrollMoveAt > CONTINUOUS_SCROLL_WINDOW_MS) {
            continuousScroll = false
        }
        lastScrollMoveAt = now
        if (!ticking && (rectView.visibility == View.VISIBLE || board.remembers && !rectView.peek)) step(now.toDouble())
        hideButtons()
        scheduleButtons()
    }

    /** Something else than before begins to move sideways, and [x] was the offset until then. Where it is on the screen comes with [slide]. */
    fun sideStart(x: Float) { board.slide(null, x) }

    /** The covers inside [r] (on the screen of [at], uptimeMillis) go sideways with it. False: there are none. */
    fun slide(r: Rect, at: Long): Boolean {
        val y = path.offset(at.toDouble(), android.os.SystemClock.uptimeMillis().toDouble())
        if (!board.slide(CoverBoard.Row(r.left, r.top + y, r.right, r.bottom + y), side.before)) return false
        sideGlide.start(android.os.SystemClock.uptimeMillis().toDouble())
        onMoved()
        return true
    }

    /** The list that scrolls reaches from [top] to [bottom] on the screen, measured at [at] (uptimeMillis): its covers end there, as its photos do. Holds until the next scan. */
    fun within(top: Int, bottom: Int, at: Long) {
        listAt = at.toDouble()
        board.within(top, bottom)
    }

    /** Thin outlines around detected photo regions; drawn only while debug labels are on. */
    fun setDebugBoxes(boxes: List<Rect>) {
        rectView.debugBoxes = if (showLabels) boxes else emptyList()
        refresh()
    }

    fun clearRects() {
        rectView.debugBoxes = emptyList()
        revealed.clear()   // untracked motion: content positions are no longer comparable
        board.clear()      // another screen: no cover fades out over it
        continuousScroll = false
        lastScrollMoveAt = 0L
        setRects(emptyList())
        FlavorHooks.onCoversCleared()
    }

    private fun scheduleButtons() {
        main.removeCallbacks(placeButtonsRunnable)
        if (!eyesAllowed || !revealEnabled) return
        val delay = revealButtonDelayMs(continuousScroll, lastScrollMoveAt, android.os.SystemClock.uptimeMillis())
        if (attached && covers.isNotEmpty()) main.postDelayed(placeButtonsRunnable, delay)
    }

    /**
     * One button per big cover that is fully on screen (largest first), in its bottom-left corner.
     * Revealed photos get a "cover again" button in the same place. Only while the screen is still.
     */
    private fun placeButtons() {
        if (!attached || veilShown || rectView.peek || !revealEnabled || !eyesAllowed) return
        val now = android.os.SystemClock.uptimeMillis().toDouble()
        // Wait while covers are still gliding or the scroll path has not settled yet.
        if (ticking || path.moving(now) || side.path.moving(now)) { scheduleButtons(); return }
        // Never rebind a button under the finger (a hold in progress would switch photos).
        if (buttons.any { it.busy } || reportButtons.any { it.busy }) { scheduleButtons(); return }
        continuousScroll = false
        val screen = wm.currentWindowMetrics.bounds
        val offset = path.offset(android.os.SystemClock.uptimeMillis().toDouble())
        val minSide = MIN_COVER_DP * density
        // The visible part of each cover: a cover cut by the screen edge gets its button in the
        // corner of what is on screen.
        val picks = covers.asSequence()
            .filter { it.revealable }
            .map { c -> c to Rect(c.rect).apply { offset(shiftX(c, side.x), shift(c, offset)); if (!intersect(screen)) setEmpty() } }
            .map { (c, r) -> c to (Keyboard.visible(intArrayOf(r.left, r.top, r.right, r.bottom), keyboard)?.let { Rect(it[0], it[1], it[2], it[3]) } ?: Rect()) }
            .filter { (_, r) -> !r.isEmpty && minOf(r.width(), r.height()) >= minSide }
            .sortedByDescending { (_, r) -> r.width().toLong() * r.height() }
            .take(MAX_BUTTONS).toList()
        for (i in buttons.indices) {
            val b = buttons[i]; val p = buttonParams[i]
            val rb = reportButtons[i]; val rp = reportButtonParams[i]
            val pick = picks.getOrNull(i)
            if (pick == null) { hideButton(b, p); hideReportButton(rb, rp); continue }
            val (c, r) = pick
            // In a gallery the button is smaller and sits closer to the corner, so a screen of covers stays calm. The window keeps its size.
            val small = minOf(r.width(), r.height()) < SMALL_COVER_DP * density
            val inset = if (small) 0 else (BUTTON_INSET_DP * density).toInt()
            val revealedNow = isRevealed(c)
            b.bind(c, when { revealedNow -> RevealMode.RECOVER; c.sure -> RevealMode.HOLD
                else -> RevealMode.REVEAL }, small)
            val x = r.left + inset; val y = r.bottom - inset - buttonPx
            val wasTouchable = p.flags and LP.FLAG_NOT_TOUCHABLE == 0
            if (p.x != x || p.y != y || !wasTouchable) {
                p.x = x; p.y = y; p.flags = p.flags and LP.FLAG_NOT_TOUCHABLE.inv()
                runCatching { wm.updateViewLayout(b, p) }
            }
            if (b.visibility != View.VISIBLE) {
                b.alpha = 0f; b.visibility = View.VISIBLE
                b.animate().alpha(1f).setDuration(BUTTON_FADE_MS).start()
            }
            if (ReportMail.shouldShowReportButton(revealedNow, c.sure, onReport != null, r.width(), buttonPx)) {
                rb.bind(c, Rect(r), small)
                val rx = minOf(x + buttonPx, screen.right - buttonPx)
                val rbTouchable = rp.flags and LP.FLAG_NOT_TOUCHABLE == 0
                if (rp.x != rx || rp.y != y || !rbTouchable) {
                    rp.x = rx; rp.y = y; rp.flags = rp.flags and LP.FLAG_NOT_TOUCHABLE.inv()
                    runCatching { wm.updateViewLayout(rb, rp) }
                }
                if (rb.visibility != View.VISIBLE) {
                    rb.alpha = 0f; rb.visibility = View.VISIBLE
                    rb.animate().alpha(1f).setDuration(BUTTON_FADE_MS).start()
                }
            } else {
                hideReportButton(rb, rp)
            }
        }
        buttonsShown = picks.isNotEmpty()
        if (buttons.any { it.visibility == View.VISIBLE && it.mode == RevealMode.REVEAL }) explainEye()
    }

    /** The first eye that a tap opens: say what it is for, once. */
    private fun explainEye() {
        if (eyeExplained) return
        eyeExplained = true
        val prefs = Prefs(context)
        if (prefs.eyeHintShown) return
        prefs.eyeHintShown = true
        showNotice(context.getString(R.string.reveal_eye_hint), EYE_HINT_MS)
    }

    private fun hideButton(b: RevealButton, p: LP) {
        if (b.visibility == View.GONE) return
        b.cancelHold(); b.animate().cancel(); b.visibility = View.GONE
        p.flags = p.flags or LP.FLAG_NOT_TOUCHABLE
        runCatching { wm.updateViewLayout(b, p) }
    }

    private fun hideReportButton(rb: ReportButton, rp: LP) {
        if (rb.visibility == View.GONE) return
        rb.cancelPress(); rb.animate().cancel(); rb.visibility = View.GONE
        rp.flags = rp.flags or LP.FLAG_NOT_TOUCHABLE
        runCatching { wm.updateViewLayout(rb, rp) }
    }

    private fun hideButtons() {
        if (!buttonsShown) return
        buttonsShown = false
        for (i in buttons.indices) {
            hideButton(buttons[i], buttonParams[i])
            hideReportButton(reportButtons[i], reportButtonParams[i])
        }
    }

    /** Hides reveal and report buttons right before a report capture (also keeps them out of API 30-33 display captures). */
    fun hideButtonsForReport() = hideButtons()

    private fun onReportButton(rb: ReportButton) {
        val c = rb.target ?: return
        val r = rb.screenRect ?: return
        onReport?.invoke(c, Rect(r))
    }

    private fun onButtonDown() { ownTouchAt = android.os.SystemClock.uptimeMillis() }

    private fun onButton(b: RevealButton) {
        val c = b.target ?: return
        when (b.mode) {
            RevealMode.RECOVER -> {
                DailyMetrics.onRecover(context, pkgNow())
                val k = contentRect(c)
                val here = revealed.filter { iou(it.at, k) >= REVEAL_IOU }
                revealed.removeAll(here)
                (here.map { it.print } + c.print).forEach { p -> p?.let(opened::remove) }
                applyRevealed()
                placeButtons()
            }
            RevealMode.HOLD, RevealMode.REVEAL -> {
                Stats.addReveal(context, sure = b.mode == RevealMode.HOLD)
                DailyMetrics.onReveal(context, pkgNow(), sure = b.mode == RevealMode.HOLD)
                revealed += Revealed(contentRect(c), c.print)
                c.print?.let(opened::add)
                while (revealed.size > MAX_REVEALED) revealed.removeAt(0)
                // The cover fades out (see [CoverBoard]) and the button turns into "cover again".
                applyRevealed()
                placeButtons()
            }
        }
    }

    /** Sure nudity tapped instead of held: say how to see it. */
    private fun onHoldHint() = showNotice(context.getString(R.string.reveal_hold_hint), HINT_MS)

    /** The covers are off the screen for one display capture ([OwnCovers]); nothing else about them changes. */
    fun setPeek(on: Boolean) {
        if (rectView.peek == on) return
        rectView.peek = on
        if (on) hideButtons() else scheduleButtons()
        if (on) refresh() else step(android.os.SystemClock.uptimeMillis().toDouble())
    }

    /** Covers drawn now (not the revealed ones), and where: screen coordinates, as they are while the content moves. */
    fun drawn(): List<Pair<CoverRect, Rect>> = board.pieces.filter { !it.leaving }.map { it.cover to Rect(it.left.toInt(), floor(it.top).toInt(), it.right.toInt(), ceil(it.bottom).toInt()) }

    /** How far the rects given to [setRects] are drawn from where they were measured, for a frame captured at offset [anchorY]. */
    fun shiftTo(anchorY: Float): Int = (this.anchorY - anchorY).toInt()

    private fun refresh() {
        // GONE when empty, so the window costs nothing to composite.
        val empty = rectView.peek || (board.pieces.isEmpty() && rectView.debugBoxes.isEmpty())
        val want = if (empty) View.GONE else View.VISIBLE
        if (rectView.visibility != want) rectView.visibility = want
        if (!empty) rectView.show(board.pieces, anchorY - glide.middle)
    }

    /**
     * The curtain shows [frame] (a heavy blur of the last scanned screen, see [Blur]) over
     * [rect], so scrolling looks like frosted glass over the page instead of a flat wall.
     * Null: the plain theme-coloured curtain.
     */
    fun setVeilFrame(frame: android.graphics.Bitmap?, rect: Rect?) {
        veilView.frame = frame
        veilView.frameRect = rect
        if (veilView.visibility == View.VISIBLE) veilView.invalidate()
    }

    /** Curtain up: a quick fade in (content was already on screen before the motion). */
    fun showVeil() {
        if (!attached || veilShown) return
        veilShown = true
        hideButtons()
        veilView.animate().cancel()
        if (veilView.visibility != View.VISIBLE) { veilView.alpha = 0f; veilView.visibility = View.VISIBLE }
        veilView.animate().alpha(1f).setDuration(FADE_IN_MS).start()
    }

    /**
     * Curtain down with a short fade, after the covers are in place. [immediate] for the
     * display-capture path (API 30-33), where the curtain must be gone before the screenshot.
     */
    fun hideVeil(immediate: Boolean = false) {
        if (!attached || !veilShown) return
        veilShown = false
        veilView.animate().cancel()
        if (immediate) {
            veilView.alpha = 0f
            veilView.visibility = View.INVISIBLE
        } else {
            veilView.animate().alpha(0f).setDuration(FADE_OUT_MS)
                .withEndAction { if (!veilShown) veilView.visibility = View.INVISIBLE }.start()
        }
    }

    private fun fullScreenParams(extraFlags: Int) = LP(
        LP.MATCH_PARENT, LP.MATCH_PARENT, LP.TYPE_ACCESSIBILITY_OVERLAY,
        LP.FLAG_NOT_FOCUSABLE or LP.FLAG_LAYOUT_IN_SCREEN or LP.FLAG_LAYOUT_NO_LIMITS or extraFlags,
        PixelFormat.TRANSLUCENT
    ).apply {
        gravity = Gravity.TOP or Gravity.START
        fitInsetsTypes = 0
        layoutInDisplayCutoutMode = LP.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
    }

    /**
     * Opaque curtain: the blurred last frame when there is one, else the theme colour. The
     * centered "hidden" mark shows only on the plain curtain; over the frosted frame it is
     * noise (the screen is obviously blurred while it moves).
     */
    private class CurtainView(context: Context) : View(context) {
        private val d = context.resources.displayMetrics.density
        var frame: android.graphics.Bitmap? = null
        var frameRect: Rect? = null
        private val framePaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
        private val mark = context.getDrawable(R.drawable.ic_eye_off)!!.mutate().apply {
            setTint(context.getColor(R.color.curtain_mark))
        }

        init { setBackgroundColor(context.getColor(R.color.curtain)) }

        override fun onDraw(canvas: Canvas) {
            val f = frame; val fr = frameRect
            if (f != null && fr != null) {
                // Stretched over the whole window, status and navigation bars included: the
                // content-only frame left dark theme bands above and below (phone, 4 Dec 2026).
                canvas.drawBitmap(f, null, Rect(0, 0, width, height), framePaint)
                return
            }
            val s = (28 * d).toInt()
            val cx = width / 2; val cy = height / 2
            mark.setBounds(cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2)
            mark.draw(canvas)
        }
    }

    /**
     * Draws the photo covers ([CoverLook]): an opaque surface each, in one pass, with a thin line along its edge and the photo's own corners. No shadow, no grain, no mark and no
     * caption (user, 15 Dec 2026: the eye in the middle and the written reason looked amateurish); the reveal button sits in the corner, and the reason stays in the skip notice.
     * Coordinates are display coordinates (window at 0,0).
     */
    private class RectView(context: Context) : View(context) {
        private var pieces: List<CoverBoard.Piece<CoverRect>> = emptyList()
        /** How far the content went since the boxes were measured. */
        private var shift = 0f
        var debugBoxes: List<Rect> = emptyList()
            set(v) { if (field.isEmpty() && v.isEmpty()) return; field = v; invalidate() }
        var showLabels = true
        var blurred = false
            set(v) { if (field != v) { field = v; invalidate() } }
        /** Nothing is drawn here ([Overlay.keyboard]). */
        var keyboard: List<IntArray> = emptyList()
            set(v) { field = v; invalidate() }
        /** Not drawn at the moment ([Overlay.setPeek]). */
        var peek = false
        /** What the last drawing showed: a frame in which no cover moved by a pixel costs nothing. */
        private var drawnAs = 0L

        fun show(p: List<CoverBoard.Piece<CoverRect>>, dy: Float) {
            pieces = p; shift = dy
            var h = p.size.toLong()
            for (c in p) {
                h = h * 31 + System.identityHashCode(c); h = h * 31 + floor(c.left).toInt(); h = h * 31 + floor(c.top).toInt()
                h = h * 31 + ceil(c.right).toInt(); h = h * 31 + ceil(c.bottom).toInt(); h = h * 31 + (c.alpha * 255).toInt()
                h = h * 31 + c.from; h = h * 31 + c.until
                h = h * 31 + System.identityHashCode(c.dress); h = h * 31 + c.dressTop.roundToInt(); h = h * 31 + c.dressLeft.roundToInt(); h = h * 31 + (c.before * 255).toInt()
            }
            if (h != drawnAs) { drawnAs = h; invalidate() }
        }
        private val d = context.resources.displayMetrics.density
        /** Without a look: flat. */
        private val flat = Paint(Paint.ANTI_ALIAS_FLAG)
        private val flatColor = context.getColor(R.color.cover)
        private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 1f }
        private val rf = RectF()
        private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(90, 86, 80); textSize = 11 * d
        }
        private val loc = IntArray(2)
        private val outline = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE; strokeWidth = 1.5f * d; color = Color.argb(200, 0, 170, 90)
        }

        override fun onDraw(canvas: Canvas) {
            // If the window was placed below a cutout or similar, shift into display coordinates.
            getLocationOnScreen(loc)
            canvas.translate(-loc[0].toFloat(), -loc[1].toFloat())
            for (k in keyboard) canvas.clipOutRect(k[0], k[1], k[2], k[3])
            if (debugBoxes.isNotEmpty()) {
                canvas.save(); canvas.translate(0f, shift)
                for (b in debugBoxes) canvas.drawRect(RectF(b), outline)
                canvas.restore()
            }
            val sw = resources.displayMetrics.widthPixels
            for (p in pieces) {
                val left = floor(p.left); val top = floor(p.top); val right = ceil(p.right); val bottom = ceil(p.bottom)
                val from = maxOf(top, p.from.toFloat()); val until = minOf(bottom, p.until.toFloat())
                if (from >= until || left >= right) continue       // gone under a bar, or out of its row
                val look = p.dress.skin?.look
                val r = look?.radius ?: 0f
                // Where the photo goes on beyond the visible part there is no corner and no line, and none of a straight one at the sides of the screen: they lie outside of what is drawn.
                val out = r + 2; val side = if (r == 0f) 2f else 0f
                rf.set(if (p.cutLeft) left - out else if (left <= 1) left - side else left, if (p.cutTop) top - out else top, if (p.cutRight) right + out else if (right >= sw - 1) right + side else right, if (p.cutBottom) bottom + out else bottom)
                canvas.save()
                if (p.cutTop || p.cutBottom || p.cutLeft || p.cutRight || from > top || until < bottom)
                    canvas.clipRect(if (p.cutLeft) left else rf.left, from, if (p.cutRight) right else rf.right, until)
                surface(canvas, p.dress, blurred, p.dressLeft, p.dressTop, r, p.alpha)
                if (p.before > 0f) {
                    val f = p.former
                    if (f != null) surface(canvas, f, blurred, p.formerLeft, p.formerTop, r, p.alpha * p.before)
                    else if (!blurred) surface(canvas, p.dress, true, p.dressLeft, p.dressTop, r, p.alpha * p.before)
                }
                if (look != null) {
                    line.color = look.line; line.alpha = (Color.alpha(look.line) * p.alpha).roundToInt()
                    rf.inset(0.5f, 0.5f)
                    if (r > 0f) canvas.drawRoundRect(rf, r - 0.5f, r - 0.5f, line) else canvas.drawRect(rf, line)
                }
                canvas.restore()
                if (showLabels) {
                    var y = top + 16 * d
                    for (row in p.cover.reason.lines()) {
                        canvas.drawText(row, left + 10 * d, y, text); y += 13 * d
                    }
                }
            }
        }

        /** The surface of [c] over [rf]. Its texture lies still on the photo, whose corner is at [left], [top]. */
        private fun surface(canvas: Canvas, c: CoverRect, field: Boolean, left: Float, top: Float, r: Float, alpha: Float) {
            val paint = c.skin?.paint(field, c.rect.width(), c.rect.height()) ?: flat.also { it.color = flatColor }
            paint.alpha = (alpha * 255).roundToInt()
            val x = left.roundToInt().toFloat(); val y = top.roundToInt().toFloat()
            canvas.translate(x, y); rf.offset(-x, -y)
            if (r > 0f) canvas.drawRoundRect(rf, r, r, paint) else canvas.drawRect(rf, paint)
            canvas.translate(-x, -y); rf.offset(x, y)
        }
    }

    /** The colours of a reveal button. [edge]: a thin line around the disc, 0 = none. */
    private class Tone(val disc: Int, val pressed: Int, val icon: Int, val track: Int, val ring: Int, val edge: Int = 0)

    /**
     * The small round button on a cover: an eye (tap to reveal), an eye with a ring (sure nudity:
     * hold [HOLD_MS] while the ring fills), or a crossed eye on a revealed photo (cover it again).
     * The window is [BUTTON_DP] for an easy hit; the visible disc is smaller. Its colours are those of what it lies on ([Tone]).
     */
    private inner class RevealButton(
        context: Context, private val onAction: (RevealButton) -> Unit, private val onDown: () -> Unit,
    ) : View(context) {
        var mode = RevealMode.REVEAL; private set
        var target: CoverRect? = null; private set
        private val d = density
        private var tone = ON_PHOTO
        private var small = false
        private val disc = Paint(Paint.ANTI_ALIAS_FLAG)
        private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND }
        private val eye = context.getDrawable(R.drawable.ic_eye)!!.mutate()
        private val eyeOff = context.getDrawable(R.drawable.ic_eye_off)!!.mutate()
        private var pressed0 = false
        val busy get() = pressed0 && visibility == View.VISIBLE
        private var progress = 0f
        private var hold: android.animation.ValueAnimator? = null
        private val arc = RectF()

        init { tint() }
        private fun tint() { eye.setTint(tone.icon); eyeOff.setTint(tone.icon) }

        fun bind(c: CoverRect, m: RevealMode, small: Boolean) {
            target = c
            if (mode != m) { mode = m; cancelHold(); invalidate() }
            val look = c.skin?.look
            val t = when { m == RevealMode.RECOVER -> ON_PHOTO; blurred || look == null -> ON_CLOUDS; look.light -> ON_LIGHT; else -> ON_DARK }
            if (tone !== t || this.small != small) { tone = t; this.small = small; tint(); invalidate() }
            contentDescription = context.getString(when (m) {
                RevealMode.RECOVER -> R.string.recover_photo
                RevealMode.HOLD -> R.string.reveal_photo_hold
                else -> R.string.reveal_photo
            })
        }

        fun cancelHold() {
            hold?.cancel(); hold = null
            if (progress != 0f || pressed0) { progress = 0f; pressed0 = false; invalidate() }
        }

        override fun onDraw(canvas: Canvas) {
            val cx = width / 2f; val cy = height / 2f
            val r = (if (small) SMALL_DISC_DP else DISC_DP) * d / 2
            disc.color = if (pressed0) tone.pressed else tone.disc
            canvas.drawCircle(cx, cy, r, disc)
            if (mode == RevealMode.HOLD) {
                arc.set(cx - r, cy - r, cx + r, cy + r)
                stroke.strokeWidth = 2.5f * d; stroke.color = tone.track
                canvas.drawCircle(cx, cy, r, stroke)
                stroke.color = tone.ring
                if (progress > 0f) canvas.drawArc(arc, -90f, 360f * progress, false, stroke)
            } else if (tone.edge != 0) { stroke.strokeWidth = 1 * d; stroke.color = tone.edge; canvas.drawCircle(cx, cy, r, stroke) }
            val s = ((if (small) SMALL_ICON_DP else ICON_DP) * d).toInt()
            val m = if (mode == RevealMode.RECOVER) eyeOff else eye
            m.setBounds((cx - s / 2).toInt(), (cy - s / 2).toInt(), (cx + s / 2).toInt(), (cy + s / 2).toInt())
            m.draw(canvas)
        }

        @SuppressLint("ClickableViewAccessibility")
        override fun onTouchEvent(e: MotionEvent): Boolean {
            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    onDown()
                    pressed0 = true; invalidate()
                    if (mode == RevealMode.HOLD) startHold()
                }
                MotionEvent.ACTION_MOVE -> {
                    val slop = 8 * d
                    if (e.x < -slop || e.y < -slop || e.x > width + slop || e.y > height + slop) cancelHold()
                }
                MotionEvent.ACTION_UP -> {
                    val wasPressed = pressed0
                    if (mode == RevealMode.HOLD) {
                        if (hold != null) { cancelHold(); if (wasPressed) onHoldHint() }
                    } else if (wasPressed) {
                        pressed0 = false; invalidate()
                        performHapticFeedback(android.view.HapticFeedbackConstants.CONTEXT_CLICK)
                        onAction(this)
                    }
                }
                MotionEvent.ACTION_CANCEL -> cancelHold()
            }
            return true
        }

        private fun startHold() {
            hold?.cancel()
            hold = android.animation.ValueAnimator.ofFloat(0f, 1f).apply {
                duration = HOLD_MS
                interpolator = android.view.animation.LinearInterpolator()
                addUpdateListener { progress = it.animatedValue as Float; invalidate() }
                addListener(object : android.animation.AnimatorListenerAdapter() {
                    private var cancelled = false
                    override fun onAnimationCancel(a: android.animation.Animator) { cancelled = true }
                    override fun onAnimationEnd(a: android.animation.Animator) {
                        if (cancelled) return
                        hold = null; progress = 0f; pressed0 = false; invalidate()
                        performHapticFeedback(android.view.HapticFeedbackConstants.CONFIRM)
                        onAction(this@RevealButton)
                    }
                })
                start()
            }
        }
    }

    /** Small round mail button shown next to "cover again" on a revealed photo, to email a false-cover report. */
    private inner class ReportButton(
        context: Context, private val onAction: (ReportButton) -> Unit, private val onDown: () -> Unit,
    ) : View(context) {
        var target: CoverRect? = null; private set
        var screenRect: Rect? = null; private set
        private val d = density
        private var small = false
        private val disc = Paint(Paint.ANTI_ALIAS_FLAG)
        private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
        private val mail = context.getDrawable(R.drawable.ic_mail)!!.mutate().apply { setTint(ON_PHOTO.icon) }
        private var pressed0 = false
        val busy get() = pressed0 && visibility == View.VISIBLE

        fun bind(c: CoverRect, rect: Rect, small: Boolean) {
            target = c
            screenRect = rect
            if (this.small != small) { this.small = small; invalidate() }
            contentDescription = context.getString(R.string.report_photo_mail)
        }

        fun cancelPress() {
            if (pressed0) { pressed0 = false; invalidate() }
        }

        override fun onDraw(canvas: Canvas) {
            val cx = width / 2f; val cy = height / 2f
            val r = (if (small) SMALL_DISC_DP else DISC_DP) * d / 2
            disc.color = if (pressed0) ON_PHOTO.pressed else ON_PHOTO.disc
            canvas.drawCircle(cx, cy, r, disc)
            if (ON_PHOTO.edge != 0) {
                stroke.strokeWidth = 1 * d; stroke.color = ON_PHOTO.edge
                canvas.drawCircle(cx, cy, r, stroke)
            }
            val s = ((if (small) SMALL_ICON_DP else ICON_DP) * d).toInt()
            mail.setBounds((cx - s / 2).toInt(), (cy - s / 2).toInt(), (cx + s / 2).toInt(), (cy + s / 2).toInt())
            mail.draw(canvas)
        }

        @SuppressLint("ClickableViewAccessibility")
        override fun onTouchEvent(e: MotionEvent): Boolean {
            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    onDown()
                    pressed0 = true; invalidate()
                }
                MotionEvent.ACTION_MOVE -> {
                    val slop = 8 * d
                    if (e.x < -slop || e.y < -slop || e.x > width + slop || e.y > height + slop) cancelPress()
                }
                MotionEvent.ACTION_UP -> {
                    val wasPressed = pressed0
                    if (wasPressed) {
                        pressed0 = false; invalidate()
                        performHapticFeedback(android.view.HapticFeedbackConstants.CONTEXT_CLICK)
                        onAction(this)
                    }
                }
                MotionEvent.ACTION_CANCEL -> cancelPress()
            }
            return true
        }
    }

    private enum class RevealMode { REVEAL, HOLD, RECOVER }

    companion object {
        /** Reveal buttons: touch window, visible disc and icon (dp); covers smaller than MIN_COVER_DP get none. */
        const val BUTTON_DP = 44
        const val DISC_DP = 32
        const val ICON_DP = 18
        const val BUTTON_INSET_DP = 6
        const val MIN_COVER_DP = 96
        /** On covers smaller than SMALL_COVER_DP (three in a row), dp. */
        const val SMALL_COVER_DP = 160
        const val SMALL_DISC_DP = 26
        const val SMALL_ICON_DP = 15
        /** The button on an open photo, on a blurred cover, and on a plain one: there it is only a shade of the surface. */
        private val ON_PHOTO = Tone(Color.argb(125, 16, 16, 20), Color.argb(185, 16, 16, 20), Color.argb(240, 255, 255, 255), Color.argb(70, 255, 255, 255), Color.WHITE, Color.argb(80, 255, 255, 255))
        private val ON_CLOUDS = Tone(Color.argb(87, 16, 17, 20), Color.argb(140, 16, 17, 20), Color.argb(235, 255, 255, 255), Color.argb(64, 255, 255, 255), Color.WHITE)
        private val ON_LIGHT = Tone(Color.argb(18, 0, 0, 0), Color.argb(40, 0, 0, 0), Color.argb(140, 0, 0, 0), Color.argb(30, 0, 0, 0), Color.argb(160, 0, 0, 0))
        private val ON_DARK = Tone(Color.argb(26, 255, 255, 255), Color.argb(56, 255, 255, 255), Color.argb(200, 255, 255, 255), Color.argb(40, 255, 255, 255), Color.argb(230, 255, 255, 255))
        const val MAX_BUTTONS = 6
        /** The screen must be still this long before the buttons appear (longer across consecutive scroll swipes). */
        const val BUTTON_DELAY_MS = 450L
        const val BUTTON_CONTINUOUS_DELAY_MS = 900L
        const val CONTINUOUS_SCROLL_WINDOW_MS = 1400L
        const val BUTTON_FADE_MS = 180L
        const val HOLD_MS = 2000L
        const val HINT_MS = 1600L
        const val EYE_HINT_MS = 5000L
        const val MAX_REVEALED = 24
        /** A cover of a later scan is the same revealed photo above this overlap. */
        const val REVEAL_IOU = 0.5f
        const val OWN_TOUCH_MS = 250L
        const val OWN_TOUCH_WAIT_MS = 40L

        fun iou(a: RectF, b: RectF): Float {
            val w = minOf(a.right, b.right) - maxOf(a.left, b.left)
            val h = minOf(a.bottom, b.bottom) - maxOf(a.top, b.top)
            if (w <= 0f || h <= 0f) return 0f
            val i = w * h
            return i / (a.width() * a.height() + b.width() * b.height() - i)
        }

        const val FADE_IN_MS = 90L
        const val FADE_OUT_MS = 140L
        const val NOTICE_MS = 2500L

        fun dp(context: Context, v: Int) = (v * context.resources.displayMetrics.density).toInt()
        fun contentRectFallback(context: Context, display: Rect): Rect {
            val res = context.resources
            fun dim(name: String): Int {
                val id = res.getIdentifier(name, "dimen", "android")
                return if (id > 0) res.getDimensionPixelSize(id) else 0
            }
            return Rect(display.left, display.top + dim("status_bar_height"),
                display.right, display.bottom - dim("navigation_bar_height"))
        }
    }
}

/** Pure helper (outside [Overlay.Companion] so JVM unit tests never initialize Android [Color.argb] constants). */
internal fun revealButtonDelayMs(continuousScroll: Boolean, lastScrollMoveAt: Long, nowMs: Long): Long =
    if (continuousScroll && lastScrollMoveAt > 0L && nowMs - lastScrollMoveAt <= Overlay.CONTINUOUS_SCROLL_WINDOW_MS)
        Overlay.BUTTON_CONTINUOUS_DELAY_MS
    else Overlay.BUTTON_DELAY_MS
