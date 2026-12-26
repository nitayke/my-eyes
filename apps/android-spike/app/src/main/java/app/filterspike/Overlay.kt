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
    /** The app on screen now, for the opt-in metrics' per-app split ([ReportApps]; any other app is "other"). */
    private val pkgNow: () -> String = { "" },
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
    /** The covers as they are drawn: the same ones from scan to scan, at their place on this frame. */
    private val board = CoverBoard<CoverRect> { a, b -> a.print != null && b.print != null && RevealedPhotos.sameScene(a.print, b.print) }
    private val glide = CoverGlide(path)
    private var ticking = false
    private val tick = android.view.Choreographer.FrameCallback { ns -> ticking = false; step(ns / 1e6) }
    /** Covers that are not needed any more fade out. Not where a screenshot shows our own covers ([OwnCovers]): half a cover in it would be taken for a photo. */
    var fades = true
    /** A photo the user opened: its place in content coordinates (the cover rect shifted by the anchor it was measured at), and what it looked like. */
    private class Revealed(val at: RectF, val print: RevealedPhotos.Print?)
    private val revealed = ArrayList<Revealed>()
    /** The same photos by what they look like, for the next visits. The service clears it when the screen goes off. */
    val opened = RevealedPhotos()
    private val buttonPx = (BUTTON_DP * density).toInt()
    private val buttons = List(MAX_BUTTONS) { RevealButton(context, ::onButton, ::onButtonDown) }
    private val buttonParams = List(MAX_BUTTONS) {
        LP(buttonPx, buttonPx, LP.TYPE_ACCESSIBILITY_OVERLAY,
            LP.FLAG_NOT_FOCUSABLE or LP.FLAG_LAYOUT_IN_SCREEN or LP.FLAG_LAYOUT_NO_LIMITS or LP.FLAG_NOT_TOUCHABLE,
            PixelFormat.TRANSLUCENT).apply {
            gravity = Gravity.TOP or Gravity.START
            fitInsetsTypes = 0
            layoutInDisplayCutoutMode = LP.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
        }
    }
    private var buttonsShown = false
    private var eyeExplained = false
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

    init {
        veilView.visibility = View.INVISIBLE
        rectView.visibility = View.GONE
        @SuppressLint("ClickableViewAccessibility")
        touchView.setOnTouchListener { _, e ->
            val down = e.actionMasked == MotionEvent.ACTION_OUTSIDE || e.actionMasked == MotionEvent.ACTION_DOWN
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
        wm.addView(rectView, rectParams)
        for (i in buttons.indices) { buttons[i].visibility = View.GONE; wm.addView(buttons[i], buttonParams[i]) }
        wm.addView(veilView, veilParams)   // added after rects and buttons, so it sits above them
        wm.addView(touchView, touchParams)
        wm.addView(noticeView, noticeParams)   // last: above the curtain
        attached = true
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
     * [wobble]: how far off they may be because it was moving then.
     */
    fun setRects(rects: List<CoverRect>, anchorY: Float = this.anchorY, wobble: Float = 0f) {
        rectView.showLabels = showLabels
        covers = rects
        this.anchorY = anchorY
        this.wobble = wobble
        followRevealed()
        applyRevealed()
        // Still screen with buttons up (a content rescan): update them in place, no blink.
        if (buttonsShown) placeButtons() else scheduleButtons()
    }

    /** The covers on screen now (revealed ones too), in the screen coordinates of a frame captured at scroll offset [anchorY]. */
    fun coversAt(anchorY: Float): List<IntArray> {
        return covers.map { val dy = shift(it, anchorY); intArrayOf(it.rect.left, it.rect.top + dy, it.rect.right, it.rect.bottom + dy) }
    }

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
        if (board.pieces.isEmpty()) glide.start(now)
        board.put(shown.map { CoverBoard.Ask(it, intArrayOf(it.rect.left, it.rect.top, it.rect.right, it.rect.bottom), it.openTop, it.openBottom) },
            anchorY, wobble, now, soft = fades && Motion.enabled)
        // Placed at once, and again on the next frame if anything moves: a cover is never drawn at an old place.
        step(now)
    }

    /** One frame of the covers' way. Asks for the next one only while something is on its way: nothing runs over a still screen. */
    private fun step(now: Double) {
        val gliding = glide.frame(now)
        val busy = board.frame(now, glide)
        refresh()
        if ((gliding || busy) && rectView.visibility == View.VISIBLE && !ticking) {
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
        if (!ticking && rectView.visibility == View.VISIBLE) step(android.os.SystemClock.uptimeMillis().toDouble())
        hideButtons()
        scheduleButtons()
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
        setRects(emptyList())
        FlavorHooks.onCoversCleared()
    }

    private fun scheduleButtons() {
        main.removeCallbacks(placeButtonsRunnable)
        if (attached && covers.isNotEmpty()) main.postDelayed(placeButtonsRunnable, BUTTON_DELAY_MS)
    }

    /**
     * One button per big cover that is fully on screen (largest first), in its bottom-left corner.
     * Revealed photos get a "cover again" button in the same place. Only while the screen is still.
     */
    private fun placeButtons() {
        if (!attached || veilShown || rectView.peek || !revealEnabled) return
        // Never rebind a button under the finger (a hold in progress would switch photos).
        if (buttons.any { it.busy }) { scheduleButtons(); return }
        val screen = wm.currentWindowMetrics.bounds
        val offset = path.offset(android.os.SystemClock.uptimeMillis().toDouble())
        val minSide = MIN_COVER_DP * density
        val inset = (BUTTON_INSET_DP * density).toInt()
        // The visible part of each cover: a cover cut by the screen edge gets its button in the
        // corner of what is on screen.
        val picks = covers.asSequence()
            .filter { it.revealable }
            .map { c -> c to Rect(c.rect).apply { offset(0, shift(c, offset)); if (!intersect(screen)) setEmpty() } }
            .filter { (_, r) -> !r.isEmpty && minOf(r.width(), r.height()) >= minSide }
            .sortedByDescending { (_, r) -> r.width().toLong() * r.height() }
            .take(MAX_BUTTONS).toList()
        for (i in buttons.indices) {
            val b = buttons[i]; val p = buttonParams[i]
            val pick = picks.getOrNull(i)
            if (pick == null) { hideButton(b, p); continue }
            val (c, r) = pick
            b.bind(c, when { isRevealed(c) -> RevealMode.RECOVER; c.sure -> RevealMode.HOLD
                else -> RevealMode.REVEAL })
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

    private fun hideButtons() {
        if (!buttonsShown) return
        buttonsShown = false
        for (i in buttons.indices) hideButton(buttons[i], buttonParams[i])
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
     * Draws the photo covers: rounded, opaque, the curtain's palette, and a small "hidden" mark
     * when the cover is big enough. Coordinates are display coordinates (window at 0,0).
     */
    private class RectView(context: Context) : View(context) {
        private var pieces: List<CoverBoard.Piece<CoverRect>> = emptyList()
        /** How far the content went since the boxes were measured. */
        private var shift = 0f
        var debugBoxes: List<Rect> = emptyList()
            set(v) { if (field.isEmpty() && v.isEmpty()) return; field = v; invalidate() }
        var showLabels = true
        /** Not drawn at the moment ([Overlay.setPeek]). */
        var peek = false
        /** What the last drawing showed: a frame in which no cover moved by a pixel costs nothing. */
        private var drawnAs = 0L

        fun show(p: List<CoverBoard.Piece<CoverRect>>, dy: Float) {
            pieces = p; shift = dy
            var h = p.size.toLong()
            for (c in p) {
                h = h * 31 + System.identityHashCode(c); h = h * 31 + c.left.toInt(); h = h * 31 + floor(c.top).toInt()
                h = h * 31 + c.right.toInt(); h = h * 31 + ceil(c.bottom).toInt(); h = h * 31 + (c.alpha * 255).toInt()
            }
            if (h != drawnAs) { drawnAs = h; invalidate() }
        }
        private val d = context.resources.displayMetrics.density
        private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = context.getColor(R.color.cover) }
        /** Draws the blur muted: 60% saturation, 88% brightness. */
        private val blurPaint = Paint(Paint.FILTER_BITMAP_FLAG).apply {
            val m = android.graphics.ColorMatrix().apply { setSaturation(0.6f) }
            m.postConcat(android.graphics.ColorMatrix().apply { setScale(0.88f, 0.88f, 0.88f, 1f) })
            colorFilter = android.graphics.ColorMatrixColorFilter(m)
        }
        /** Fine monochrome grain (a tiled noise bitmap, fixed seed), like frosted glass. */
        private val grain = Paint().apply {
            val n = 96
            val px = IntArray(n * n)
            val rnd = java.util.Random(7)
            for (i in px.indices) {
                val v = if (rnd.nextBoolean()) 255 else 0
                px[i] = Color.argb(rnd.nextInt(16), v, v, v)
            }
            val bmp = android.graphics.Bitmap.createBitmap(px, n, n, android.graphics.Bitmap.Config.ARGB_8888)
            shader = android.graphics.BitmapShader(bmp, android.graphics.Shader.TileMode.REPEAT, android.graphics.Shader.TileMode.REPEAT)
        }
        private val clip = android.graphics.Path()
        /** Soft card shadow under covers that do not fill the screen width. */
        private val shadow = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = context.getColor(R.color.cover)
            setShadowLayer(10 * d, 0f, 2 * d, Color.argb(70, 0, 0, 0))
        }
        private val scrim = Paint()
        private val hairline = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE; strokeWidth = 1 * d; color = Color.argb(45, 255, 255, 255)
        }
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
            if (debugBoxes.isNotEmpty()) {
                canvas.save(); canvas.translate(0f, shift)
                for (b in debugBoxes) canvas.drawRect(RectF(b), outline)
                canvas.restore()
            }
            val sw = resources.displayMetrics.widthPixels
            for (p in pieces) {
                val c = p.cover
                val rf = RectF(p.left, floor(p.top), p.right, ceil(p.bottom))
                val layer = if (p.alpha < 1f) canvas.saveLayerAlpha(rf, (p.alpha * 255).toInt()) else -1
                // Edge to edge covers (a full-screen video) get square corners: a rounded card
                // inset from nothing looked like a glitch. Smaller covers are soft cards.
                val full = rf.width() >= sw - 2 * d
                val r = if (full) 0f else 14 * d
                if (!full) canvas.drawRoundRect(rf, r, r, shadow)
                val blur = c.blur
                if (blur != null) {
                    // Opaque fill first (blurred pixels are opaque too; this only guards the edges).
                    canvas.drawRoundRect(rf, r, r, fill)
                    clip.reset(); clip.addRoundRect(rf, r, r, android.graphics.Path.Direction.CW)
                    canvas.save(); canvas.clipPath(clip)
                    // Frosted glass: the blur muted (less colour, a little darker), a faint sheen at
                    // the top, a calm darkening towards the bottom, and fine grain over it all.
                    canvas.drawBitmap(blur, null, rf, blurPaint)
                    scrim.shader = android.graphics.LinearGradient(0f, rf.top, 0f, rf.bottom,
                        intArrayOf(Color.argb(26, 255, 255, 255), Color.argb(0, 255, 255, 255), Color.argb(70, 0, 0, 0)),
                        floatArrayOf(0f, 0.35f, 1f), android.graphics.Shader.TileMode.CLAMP)
                    canvas.drawRect(rf, scrim)
                    canvas.drawRect(rf, grain)
                    canvas.restore()
                    if (!full) canvas.drawRoundRect(rf, r, r, hairline)
                } else {
                    // Plain cover: the same glass finish over the theme colour, so it is not a flat block.
                    canvas.drawRoundRect(rf, r, r, fill)
                    clip.reset(); clip.addRoundRect(rf, r, r, android.graphics.Path.Direction.CW)
                    canvas.save(); canvas.clipPath(clip)
                    scrim.shader = android.graphics.LinearGradient(0f, rf.top, 0f, rf.bottom,
                        intArrayOf(Color.argb(22, 255, 255, 255), Color.argb(0, 255, 255, 255), Color.argb(40, 0, 0, 0)),
                        floatArrayOf(0f, 0.4f, 1f), android.graphics.Shader.TileMode.CLAMP)
                    canvas.drawRect(rf, scrim)
                    canvas.drawRect(rf, grain)
                    canvas.restore()
                    if (!full) canvas.drawRoundRect(rf, r, r, hairline)
                }
                // No mark and no caption on the cover (user, 15 Dec 2026: the eye in the middle and the
                // written reason looked amateurish). The glass itself says "hidden"; the reveal button
                // sits in the corner, and the reason stays in the skip notice.
                if (showLabels) {
                    var y = rf.top + 16 * d
                    for (line in c.reason.lines()) {
                        canvas.drawText(line, rf.left + 10 * d, y, text); y += 13 * d
                    }
                }
                if (layer >= 0) canvas.restoreToCount(layer)
            }
        }
    }

    /**
     * The small round button on a cover: an eye (tap to reveal), an eye with a ring (sure nudity:
     * hold [HOLD_MS] while the ring fills), or a crossed eye on a revealed photo (cover it again).
     * The window is [BUTTON_DP] for an easy hit; the visible disc is smaller.
     */
    private inner class RevealButton(
        context: Context, private val onAction: (RevealButton) -> Unit, private val onDown: () -> Unit,
    ) : View(context) {
        var mode = RevealMode.REVEAL; private set
        var target: CoverRect? = null; private set
        private val d = density
        private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(125, 16, 16, 20) }
        private val fillPressed = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(185, 16, 16, 20) }
        private val edge = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE; strokeWidth = 1 * d; color = Color.argb(80, 255, 255, 255)
        }
        private val track = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE; strokeWidth = 2.5f * d; color = Color.argb(70, 255, 255, 255)
        }
        private val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE; strokeWidth = 2.5f * d; color = Color.WHITE; strokeCap = Paint.Cap.ROUND
        }
        private val eye = context.getDrawable(R.drawable.ic_eye)!!.mutate().apply { setTint(Color.argb(240, 255, 255, 255)) }
        private val eyeOff = context.getDrawable(R.drawable.ic_eye_off)!!.mutate().apply { setTint(Color.argb(240, 255, 255, 255)) }
        private var pressed0 = false
        val busy get() = pressed0 && visibility == View.VISIBLE
        private var progress = 0f
        private var hold: android.animation.ValueAnimator? = null
        private val arc = RectF()

        fun bind(c: CoverRect, m: RevealMode) {
            target = c
            if (mode != m) { mode = m; cancelHold(); invalidate() }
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
            val r = DISC_DP * d / 2
            canvas.drawCircle(cx, cy, r, if (pressed0) fillPressed else fill)
            if (mode == RevealMode.HOLD) {
                arc.set(cx - r, cy - r, cx + r, cy + r)
                canvas.drawCircle(cx, cy, r, track)
                if (progress > 0f) canvas.drawArc(arc, -90f, 360f * progress, false, ring)
            } else canvas.drawCircle(cx, cy, r, edge)
            val s = (ICON_DP * d).toInt()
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

    private enum class RevealMode { REVEAL, HOLD, RECOVER }

    companion object {
        /** Reveal buttons: touch window, visible disc and icon (dp); covers smaller than MIN_COVER_DP get none. */
        const val BUTTON_DP = 44
        const val DISC_DP = 32
        const val ICON_DP = 18
        const val BUTTON_INSET_DP = 6
        const val MIN_COVER_DP = 96
        const val MAX_BUTTONS = 6
        /** The screen must be still this long before the buttons appear. */
        const val BUTTON_DELAY_MS = 450L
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
