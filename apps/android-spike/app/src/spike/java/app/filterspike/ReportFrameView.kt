package app.filterspike

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.DashPathEffect
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * The last frame, fit to the view. Covered photos are drawn covered (opaque), as the user saw them. The user taps
 * a photo to pick it, or (for a miss) drags a box over a photo the app never found.
 */
@SuppressLint("ViewConstructor")
class ReportFrameView(context: Context, private val frame: ReportFrame, private val missMode: Boolean) : View(context) {

    /** Index into frame.regions, or -1 for the user's own box, or null for nothing picked. */
    var picked: Int? = null; private set
    /** The user's box, in frame coordinates. */
    var drawn: Rect? = null; private set
    /** Show the picked covered photo uncovered (the user asked to check it). */
    var peek = false
        set(v) { field = v; invalidate() }
    var onPick: (() -> Unit)? = null

    private val m = Matrix()
    private val inv = Matrix()
    private val density = resources.displayMetrics.density
    private val coverPaint = Paint().apply { color = context.getColor(R.color.cover) }
    private val outline = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 1.5f * density; color = context.getColor(R.color.ink_muted)
        pathEffect = DashPathEffect(floatArrayOf(8 * density, 6 * density), 0f)
    }
    private val pick = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 4 * density; color = context.getColor(R.color.accent_bright)
    }
    private val bmpPaint = Paint(Paint.FILTER_BITMAP_FLAG)

    /** The photos a tap can pick: covered ones for "covered for nothing", uncovered ones for "missed". */
    private fun pickable(r: FrameRegion) = r.covered != missMode

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        val s = min(w.toFloat() / frame.bmp.width, h.toFloat() / frame.bmp.height)
        m.setScale(s, s)
        m.postTranslate((w - frame.bmp.width * s) / 2f, (h - frame.bmp.height * s) / 2f)
        m.invert(inv)
    }

    fun pickedRect(): Rect? = when (val p = picked) {
        null -> null
        -1 -> drawn
        else -> frame.regions[p].rect
    }

    override fun onDraw(c: Canvas) {
        c.save(); c.concat(m)
        c.drawBitmap(frame.bmp, 0f, 0f, bmpPaint)
        for ((i, r) in frame.regions.withIndex()) {
            if (r.covered && !(peek && picked == i)) c.drawRect(r.rect, coverPaint)
            else if (pickable(r)) c.drawRect(r.rect, outline)
        }
        c.restore()
        pickedRect()?.let { r ->
            val f = RectF(r); m.mapRect(f); c.drawRect(f, pick)
        }
        dragRect()?.let { c.drawRect(it, pick) }
    }

    private var downX = 0f
    private var downY = 0f
    private var curX = 0f
    private var curY = 0f
    private var dragging = false

    private fun dragRect(): RectF? = if (!dragging) null else
        RectF(min(downX, curX), min(downY, curY), max(downX, curX), max(downY, curY))

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> { downX = e.x; downY = e.y; curX = e.x; curY = e.y; dragging = false }
            MotionEvent.ACTION_MOVE -> {
                curX = e.x; curY = e.y
                if (missMode && (abs(curX - downX) > 12 * density || abs(curY - downY) > 12 * density)) dragging = true
                if (dragging) invalidate()
            }
            MotionEvent.ACTION_UP -> {
                if (dragging) {
                    val f = dragRect()!!; inv.mapRect(f)
                    val r = Rect(f.left.toInt(), f.top.toInt(), f.right.toInt(), f.bottom.toInt())
                    r.intersect(0, 0, frame.bmp.width, frame.bmp.height)
                    dragging = false
                    if (r.width() >= 24 && r.height() >= 24) { drawn = r; picked = -1; peek = false; onPick?.invoke() }
                } else {
                    val p = floatArrayOf(e.x, e.y); inv.mapPoints(p)
                    // The smallest pickable photo under the finger; under a cover, first the photo that caused it.
                    val hit = frame.regions.withIndex()
                        .filter { (_, r) -> pickable(r) && r.rect.contains(p[0].toInt(), p[1].toInt()) }
                        .minWithOrNull(compareBy({ (_, r) -> !missMode && !r.cause }, { (_, r) -> r.rect.width() * r.rect.height() }))
                    if (hit != null) { picked = hit.index; peek = false; onPick?.invoke() }
                }
                invalidate()
            }
            MotionEvent.ACTION_CANCEL -> { dragging = false; invalidate() }
        }
        return true
    }
}
