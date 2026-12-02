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
 * - rects: the matte rectangles over detections. Never touchable.
 * - veil: one fixed full-content "frosted glass" layer shown while the screen moves.
 *   Uses compositor blur-behind (API 31+) when the device allows it, else an opaque matte.
 * - touch: a 1x1 window with FLAG_WATCH_OUTSIDE_TOUCH that reports finger-down anywhere
 *   (ACTION_OUTSIDE, no coordinates) before the first scroll event arrives.
 *
 * Main thread only.
 */
class Overlay(private val context: Context, private val onTouchDown: () -> Unit) {

    private val wm = context.getSystemService(WindowManager::class.java)
    private val density = context.resources.displayMetrics.density

    private val rectView = RectView(context)
    private val veilView = View(context)
    private val touchView = View(context)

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

    val blurSupported: Boolean
        get() = Build.VERSION.SDK_INT >= 31 && wm.isCrossWindowBlurEnabled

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
        attached = true
    }

    /** Removes every window, e.g. inside banking apps (tapjacking protection). */
    fun detach() {
        if (!attached) return
        runCatching { wm.removeView(rectView) }
        runCatching { wm.removeView(veilView) }
        runCatching { wm.removeView(touchView) }
        attached = false
        veilShown = false
        rectView.rects = emptyList()
    }

    val isAttached get() = attached

    fun setRects(rects: List<CoverRect>) {
        rectView.showLabels = showLabels
        rectView.rects = rects
        refresh()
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

    fun showVeil() {
        if (!attached || veilShown) return
        val blur = blurSupported
        if (Build.VERSION.SDK_INT >= 31 && blur) {
            veilParams.flags = veilParams.flags or LP.FLAG_BLUR_BEHIND
            veilParams.blurBehindRadius = (28 * density).toInt()
            veilView.setBackgroundColor(Color.argb(110, 236, 232, 226))
        } else {
            veilView.setBackgroundColor(Color.argb(240, 214, 210, 204))
        }
        veilView.visibility = View.VISIBLE
        wm.updateViewLayout(veilView, veilParams)
        veilShown = true
    }

    fun hideVeil() {
        if (!attached || !veilShown) return
        if (Build.VERSION.SDK_INT >= 31) {
            veilParams.flags = veilParams.flags and LP.FLAG_BLUR_BEHIND.inv()
            veilParams.blurBehindRadius = 0
        }
        veilView.visibility = View.INVISIBLE
        wm.updateViewLayout(veilView, veilParams)
        veilShown = false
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

    /** Draws rounded matte rectangles. Coordinates are display coordinates (window at 0,0). */
    private class RectView(context: Context) : View(context) {
        var rects: List<CoverRect> = emptyList()
        var debugBoxes: List<Rect> = emptyList()
        var showLabels = true
        private val d = context.resources.displayMetrics.density
        private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(214, 210, 204) }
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
            for (b in debugBoxes) canvas.drawRect(RectF(b), outline)
            val r = 16 * d
            for (c in rects) {
                canvas.drawRoundRect(RectF(c.rect), r, r, fill)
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
