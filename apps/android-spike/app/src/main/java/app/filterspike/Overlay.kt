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

/**
 * Three TYPE_ACCESSIBILITY_OVERLAY windows. Accessibility overlays are trusted windows,
 * so touches pass through them even when they are opaque (unlike TYPE_APPLICATION_OVERLAY
 * on Android 12+).
 *
 * - rects: the covers over photos (opaque, rounded, a small "hidden" mark). Never touchable.
 * - veil: one fixed full-screen opaque "curtain" shown while the screen moves, in the app's
 *   calm theme color (follows light/dark), with a short fade. Replaced the frosted blur-behind,
 *   which looked washed-out and broken (user, 3 Dec 2026).
 * - touch: a 1x1 window with FLAG_WATCH_OUTSIDE_TOUCH that reports finger-down anywhere
 *   (ACTION_OUTSIDE, no coordinates) before the first scroll event arrives.
 *
 * Main thread only.
 */
class Overlay(private val context: Context, private val onTouchDown: () -> Unit) {

    private val wm = context.getSystemService(WindowManager::class.java)
    private val density = context.resources.displayMetrics.density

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

    val currentRects: List<CoverRect> get() = rectView.rects

    init {
        veilView.visibility = View.INVISIBLE
        rectView.visibility = View.GONE
        @SuppressLint("ClickableViewAccessibility")
        touchView.setOnTouchListener { _, e ->
            if (touchEnabled &&
                (e.actionMasked == MotionEvent.ACTION_OUTSIDE || e.actionMasked == MotionEvent.ACTION_DOWN)
            ) onTouchDown()
            false
        }
    }

    fun attach() {
        if (attached) return
        wm.addView(rectView, rectParams)
        wm.addView(veilView, veilParams)   // added after rects, so it sits above them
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
        runCatching { wm.removeView(veilView) }
        runCatching { wm.removeView(touchView) }
        noticeView.removeCallbacks(hideNotice)
        noticeView.visibility = View.GONE
        runCatching { wm.removeView(noticeView) }
        attached = false
        veilShown = false
        veilView.animate().cancel()
        rectView.rects = emptyList()
    }

    val isAttached get() = attached

    /**
     * [anchorY]: the [ScrollTracker] offset when the frame these rects come from was captured.
     * Rects are drawn shifted by how far the content scrolled since (see [setScroll]).
     */
    fun setRects(rects: List<CoverRect>, anchorY: Float = rectView.contentY) {
        rectView.showLabels = showLabels
        rectView.rects = rects
        rectView.anchorY = anchorY
        refresh()
    }

    /** Same covers with updated fields (e.g. holes): keeps the scroll anchor they were measured at. */
    fun replaceRects(rects: List<CoverRect>) = setRects(rects, rectView.anchorY)

    /** How far the content scrolled since the current covers were captured (0 = they line up). */
    val scrollShift: Float get() = rectView.anchorY - rectView.contentY

    /**
     * The content's current scroll offset, and how much to stretch each cover towards the side
     * new content comes from ([leadPx] > 0: content moves up, so covers grow upwards).
     */
    fun setScroll(scrollY: Float, leadPx: Int) {
        if (scrollY == rectView.contentY && leadPx == rectView.leadPx) return
        rectView.contentY = scrollY
        rectView.leadPx = leadPx
        if (rectView.visibility == View.VISIBLE) rectView.invalidate()
    }

    /** Thin outlines around detected photo regions; drawn only while debug labels are on. */
    fun setDebugBoxes(boxes: List<Rect>) {
        rectView.debugBoxes = if (showLabels) boxes else emptyList()
        refresh()
    }

    fun clearRects() {
        rectView.debugBoxes = emptyList()
        setRects(emptyList())
    }

    private fun refresh() {
        // GONE when empty, so the window costs nothing to composite.
        val empty = rectView.rects.isEmpty() && rectView.debugBoxes.isEmpty()
        rectView.visibility = if (empty) View.GONE else View.VISIBLE
        rectView.invalidate()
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
        var rects: List<CoverRect> = emptyList()
        var debugBoxes: List<Rect> = emptyList()
        var showLabels = true
        /** Scroll offset the rects were measured at, and the current one (see [ScrollTracker]). */
        var anchorY = 0f
        var contentY = 0f
        /** Signed: > 0 stretches covers upwards (content moving up), < 0 downwards. */
        var leadPx = 0
        private val d = context.resources.displayMetrics.density
        private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = context.getColor(R.color.cover) }
        private val blurPaint = Paint(Paint.FILTER_BITMAP_FLAG)
        // Light glass chip: neutral on any blurred colour (the theme-coloured disc looked heavy).
        private val disc = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(70, 0, 0, 0) }
        private val blurMark = context.getDrawable(R.drawable.ic_eye_off)!!.mutate().apply {
            setTint(Color.argb(235, 255, 255, 255))
        }
        private val clip = android.graphics.Path()
        private val caption = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(245, 255, 255, 255); textSize = 13 * d; textAlign = Paint.Align.CENTER
            typeface = android.graphics.Typeface.create("sans-serif-medium", android.graphics.Typeface.NORMAL)
        }
        /** Soft card shadow under covers that do not fill the screen width. */
        private val shadow = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = context.getColor(R.color.cover)
            setShadowLayer(10 * d, 0f, 2 * d, Color.argb(70, 0, 0, 0))
        }
        private val scrim = Paint()
        private val hairline = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE; strokeWidth = 1 * d; color = Color.argb(45, 255, 255, 255)
        }
        /** Erases a hole in the cover layer with a feathered edge (fades in over ~8 dp). */
        private val erase = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            xfermode = android.graphics.PorterDuffXfermode(android.graphics.PorterDuff.Mode.DST_OUT)
            maskFilter = android.graphics.BlurMaskFilter(8 * d, android.graphics.BlurMaskFilter.Blur.NORMAL)
        }
        /** Frosted chip behind the mark and caption. */
        private val chip = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(95, 20, 20, 24) }
        private val chipEdge = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE; strokeWidth = 1 * d; color = Color.argb(60, 255, 255, 255)
        }
        private val mark = context.getDrawable(R.drawable.ic_eye_off)!!.mutate().apply {
            setTint(context.getColor(R.color.cover_mark))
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
            // Content scrolled down by (contentY - anchorY) since capture: everything moved up.
            canvas.translate(0f, anchorY - contentY)
            for (b in debugBoxes) canvas.drawRect(RectF(b), outline)
            val sw = resources.displayMetrics.widthPixels
            for (c in rects) {
                val rf = RectF(c.rect)
                if (leadPx > 0) rf.top -= leadPx else rf.bottom -= leadPx
                // Edge to edge covers (a full-screen video) get square corners: a rounded card
                // inset from nothing looked like a glitch. Smaller covers are soft cards.
                val full = c.rect.width() >= sw - 2 * d
                val r = if (full) 0f else 14 * d
                if (!full) canvas.drawRoundRect(rf, r, r, shadow)
                // Holes need their own layer: they erase the cover, not what is below it.
                val layered = c.holes.isNotEmpty()
                if (layered) canvas.saveLayer(rf, null)
                val blur = c.blur
                if (blur != null) {
                    // Opaque fill first (blurred pixels are opaque too; this only guards the edges).
                    canvas.drawRoundRect(rf, r, r, fill)
                    clip.reset(); clip.addRoundRect(rf, r, r, android.graphics.Path.Direction.CW)
                    canvas.save(); canvas.clipPath(clip)
                    canvas.drawBitmap(blur, null, rf, blurPaint)
                    // A calm darkening towards the bottom gives depth and keeps white marks readable.
                    scrim.shader = android.graphics.LinearGradient(0f, rf.top, 0f, rf.bottom,
                        Color.argb(20, 0, 0, 0), Color.argb(90, 0, 0, 0), android.graphics.Shader.TileMode.CLAMP)
                    canvas.drawRect(rf, scrim)
                    canvas.restore()
                    if (!full) canvas.drawRoundRect(rf, r, r, hairline)
                } else {
                    canvas.drawRoundRect(rf, r, r, fill)
                }
                if (layered) {
                    // Soft-edged cut-outs over the app's own text and buttons (FilterService.chromeHoles).
                    for (h in c.holes) {
                        canvas.drawRoundRect(RectF(h), 10 * d, 10 * d, erase)
                    }
                    canvas.restore()
                }
                val minSide = minOf(c.rect.width(), c.rect.height())
                if (minSide >= 40 * d) {
                    val cx = c.rect.exactCenterX(); val cy = c.rect.exactCenterY()
                    val m = if (blur != null) blurMark else mark
                    val big = c.why.isNotEmpty() && minSide >= 110 * d && c.rect.width() >= 140 * d
                    if (big) {
                        // One glass chip: the mark and what the model saw, side by side.
                        val s = 16 * d
                        val gap = 6 * d
                        val tw = caption.measureText(c.why)
                        val w = s + gap + tw + 2 * 12 * d
                        val h = 32 * d
                        val pill = RectF(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                        canvas.drawRoundRect(pill, h / 2, h / 2, chip)
                        canvas.drawRoundRect(pill, h / 2, h / 2, chipEdge)
                        // RTL: the mark on the right, text to its left.
                        val ml = pill.right - 12 * d - s
                        m.setBounds(ml.toInt(), (cy - s / 2).toInt(), (ml + s).toInt(), (cy + s / 2).toInt())
                        m.draw(canvas)
                        canvas.drawText(c.why, ml - gap - tw / 2, cy - (caption.descent() + caption.ascent()) / 2, caption)
                    } else {
                        val s = 18 * d
                        if (blur != null) canvas.drawCircle(cx, cy, s * 0.85f, chip)
                        m.setBounds((cx - s / 2).toInt(), (cy - s / 2).toInt(), (cx + s / 2).toInt(), (cy + s / 2).toInt())
                        m.draw(canvas)
                    }
                }
                if (showLabels) {
                    var y = c.rect.top + 16 * d
                    for (line in c.reason.lines()) {
                        canvas.drawText(line, c.rect.left + 10 * d, y, text); y += 13 * d
                    }
                }
            }
        }
    }

    companion object {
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
