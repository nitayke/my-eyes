package app.filterspike

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PathMeasure
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import android.util.AttributeSet
import android.view.View
import android.view.animation.DecelerateInterpolator
import android.view.animation.OvershootInterpolator
import androidx.core.graphics.ColorUtils
import androidx.core.view.animation.PathInterpolatorCompat
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/**
 * The home screen's one glowing object: a sphere with a shield, two thin rings with slowly turning
 * arcs and a few drifting specks. Lit (filter running) it glows jade and breathes; dark (filter off)
 * it is grey and still. [playIntro] grows it in, [setLit] ignites or dims it with a ripple.
 * Pure Canvas, no bitmaps; it stops redrawing when hidden or when the phone's animations are off.
 */
class OrbView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {

    private val dp = resources.displayMetrics.density
    private val animate = ValueAnimator.areAnimatorsEnabled()
    private val t0 = System.nanoTime()

    private var lit = 0f          // 0 dark .. 1 lit (animated)
    private var intro = 1f        // 0 .. 1, grow-in progress
    private var ripple = 0f       // 1 -> 0 after an ignition
    private var litTarget = false
    private var litAnim: ValueAnimator? = null

    private val accent = context.getColor(R.color.accent)
    private val accentBright = context.getColor(R.color.accent_bright)
    private val onCore = intArrayOf(context.getColor(R.color.accent_core), accent,
        context.getColor(R.color.accent_deep), Color.rgb(0x0C, 0x2E, 0x26))
    private val offCore = intArrayOf(Color.rgb(0x5A, 0x64, 0x5F), Color.rgb(0x33, 0x3C, 0x38),
        Color.rgb(0x1E, 0x25, 0x22), Color.rgb(0x0E, 0x13, 0x11))
    private val grey = Color.rgb(0x8E, 0x98, 0x93)
    private val iconOn = context.getColor(R.color.on_accent)
    private val iconOff = Color.rgb(0x9A, 0xA4, 0x9F)

    private val glow = Paint(Paint.ANTI_ALIAS_FLAG)
    private val core = Paint(Paint.ANTI_ALIAS_FLAG)
    private val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val speck = Paint(Paint.ANTI_ALIAS_FLAG)
    private val icon = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 2f; strokeCap = Paint.Cap.ROUND; strokeJoin = Paint.Join.ROUND
    }
    private val oval = RectF()

    private val shield = Path().apply {
        moveTo(12f, 3f); lineTo(19f, 6f); lineTo(19f, 11f)
        cubicTo(19f, 15.5f, 16f, 19.3f, 12f, 21f); cubicTo(8f, 19.3f, 5f, 15.5f, 5f, 11f)
        lineTo(5f, 6f); close()
    }
    private val check = Path().apply { moveTo(9f, 12f); lineTo(11f, 14f); lineTo(15f, 10f) }
    private val checkMeasure = PathMeasure(check, false)
    private val checkLen = checkMeasure.length
    private val checkPart = Path()

    // Specks: orbit radius (fraction of R), angular speed (rad/s), phase, size (dp), twinkle phase.
    private val specks = Array(14) { i ->
        val r = 0.56f + (i * 37 % 45) / 100f
        floatArrayOf(r, (if (i % 2 == 0) 1 else -1) * (0.10f + (i * 13 % 17) / 100f),
            i * 2.39996f, 1.4f + (i * 7 % 5) * 0.4f, i * 1.7f)
    }

    private var glowShaderR = -1f
    private var coreKey = Float.NaN

    /** Grows the orb in from small and dim (first look at the screen). */
    fun playIntro(delayMs: Long = 0) {
        if (!animate) { intro = 1f; invalidate(); return }
        intro = 0f
        ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 1500; startDelay = delayMs
            interpolator = PathInterpolatorCompat.create(0.16f, 1f, 0.3f, 1f)
            addUpdateListener { intro = it.animatedValue as Float; invalidate() }
            start()
        }
        invalidate()
    }

    /** Lit = the filter is running. Animated (with a ripple when igniting) unless [now]. */
    fun setLit(on: Boolean, now: Boolean = false) {
        if (on == litTarget && litAnim == null && (lit == if (on) 1f else 0f)) return
        litTarget = on
        litAnim?.cancel()
        val target = if (on) 1f else 0f
        if (now || !animate) { lit = target; litAnim = null; invalidate(); return }
        litAnim = ValueAnimator.ofFloat(lit, target).apply {
            duration = if (on) 1400 else 700
            interpolator = DecelerateInterpolator(1.6f)
            addUpdateListener { lit = it.animatedValue as Float; invalidate() }
            doOnEnd { litAnim = null }
            start()
        }
        if (on) ValueAnimator.ofFloat(1f, 0f).apply {
            duration = 1300; interpolator = DecelerateInterpolator()
            addUpdateListener { ripple = it.animatedValue as Float; invalidate() }
            start()
        }
    }

    private inline fun ValueAnimator.doOnEnd(crossinline f: () -> Unit) =
        addListener(object : android.animation.AnimatorListenerAdapter() {
            override fun onAnimationEnd(animation: android.animation.Animator) = f()
        })

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat(); val h = height.toFloat()
        if (w <= 0f || h <= 0f) return
        val cx = w / 2f; val cy = h / 2f
        val big = min(w, h) / 2f
        val t = (System.nanoTime() - t0) / 1e9f
        val breath = if (animate) 0.5f + 0.5f * sin(t * 2f * Math.PI.toFloat() / 3.6f) else 0.5f
        val grow = OVERSHOOT.getInterpolation(intro)
        val scale = 0.55f + 0.45f * grow
        val r = big * 0.82f            // rings and specks live inside this
        val coreBase = r * 0.52f * scale
        val coreR = coreBase * (1f + 0.02f * breath * lit)

        // Glow: one radial gradient, alpha carries the state.
        if (glowShaderR != big) {
            glowShaderR = big
            glow.shader = RadialGradient(cx, cy, big, intArrayOf(accent, ColorUtils.setAlphaComponent(accent, 70), Color.TRANSPARENT),
                floatArrayOf(0f, 0.45f, 1f), Shader.TileMode.CLAMP)
        }
        val glowA = (0.06f + 0.46f * lit) * (0.8f + 0.2f * breath) * intro
        glow.alpha = (255 * glowA).toInt().coerceIn(0, 255)
        canvas.drawCircle(cx, cy, big * (0.94f + 0.06f * breath * lit), glow)

        // Rings, drawn in during the intro.
        val ringColor = ColorUtils.blendARGB(grey, accentBright, lit)
        val sweep = 360f * DECEL.getInterpolation(intro)
        ring.strokeWidth = 1f * dp
        for ((k, rr) in floatArrayOf(r, r * 0.78f).withIndex()) {
            ring.color = ColorUtils.setAlphaComponent(ringColor, if (k == 0) 46 else 72)
            oval.set(cx - rr, cy - rr, cx + rr, cy + rr)
            canvas.drawArc(oval, -90f, sweep, false, ring)
        }
        // Turning arcs: a quiet sign of life (slow, and only when lit).
        if (lit > 0.01f && intro > 0.5f) {
            ring.strokeWidth = 2f * dp; ring.strokeCap = Paint.Cap.ROUND
            ring.color = ColorUtils.setAlphaComponent(accentBright, (150 * lit * intro).toInt())
            var rr = r * 0.78f
            oval.set(cx - rr, cy - rr, cx + rr, cy + rr)
            val a1 = t * 22f
            canvas.drawArc(oval, a1, 38f, false, ring)
            canvas.drawArc(oval, a1 + 180f, 22f, false, ring)
            rr = r
            oval.set(cx - rr, cy - rr, cx + rr, cy + rr)
            ring.color = ColorUtils.setAlphaComponent(accentBright, (90 * lit * intro).toInt())
            canvas.drawArc(oval, -t * 13f + 40f, 64f, false, ring)
            ring.strokeCap = Paint.Cap.BUTT
        }

        // Specks on slow orbits, spreading out with the intro and pushed out by an ignition.
        val speckColor = ColorUtils.blendARGB(grey, accentBright, lit)
        for (s in specks) {
            val ang = s[2] + t * s[1]
            val rad = r * s[0] * (0.35f + 0.65f * grow) * (1f + 0.25f * ripple)
            val tw = 0.5f + 0.5f * sin(t * 1.3f + s[4])
            speck.color = ColorUtils.setAlphaComponent(speckColor, (255 * (0.10f + (0.25f + 0.5f * tw) * lit) * intro).toInt().coerceIn(0, 255))
            canvas.drawCircle(cx + rad * cos(ang), cy + rad * sin(ang), s[3] * dp * 0.5f * (1f + lit * 0.4f), speck)
        }

        // Ignition ripple.
        if (ripple > 0.01f) {
            ring.strokeWidth = 2f * dp
            ring.color = ColorUtils.setAlphaComponent(accentBright, (200 * ripple).toInt())
            canvas.drawCircle(cx, cy, coreR + (big - coreR) * (1f - ripple), ring)
        }

        // The sphere: highlight up-left, deep at the rim. Its shader is rebuilt only as the state moves.
        val key = lit * 100000f + coreBase
        if (key != coreKey) {
            coreKey = key
            val cols = IntArray(4) { ColorUtils.blendARGB(offCore[it], onCore[it], lit) }
            core.shader = RadialGradient(cx - coreBase * 0.24f, cy - coreBase * 0.3f, coreBase * 1.3f, cols,
                floatArrayOf(0f, 0.32f, 0.72f, 1f), Shader.TileMode.CLAMP)
        }
        core.alpha = (255 * (0.3f + 0.7f * intro)).toInt()
        canvas.drawCircle(cx, cy, coreR, core)

        // Shield, and its check mark drawn in as the orb lights.
        val iconW = coreR * 0.86f
        canvas.save()
        canvas.translate(cx - iconW / 2f, cy - iconW / 2f)
        canvas.scale(iconW / 24f, iconW / 24f)
        icon.color = ColorUtils.blendARGB(iconOff, iconOn, lit)
        icon.alpha = (255 * intro).toInt()
        canvas.drawPath(shield, icon)
        val chk = ((lit - 0.35f) / 0.65f).coerceIn(0f, 1f)
        if (chk > 0f) {
            checkPart.reset()
            checkMeasure.getSegment(0f, checkLen * chk, checkPart, true)
            canvas.drawPath(checkPart, icon)
        }
        canvas.restore()

        if (animate && isShown) postInvalidateOnAnimation()
    }

    override fun onVisibilityAggregated(isVisible: Boolean) {
        super.onVisibilityAggregated(isVisible)
        if (isVisible) invalidate()
    }

    companion object {
        private val OVERSHOOT = OvershootInterpolator(1.1f)
        private val DECEL = DecelerateInterpolator(2f)
    }
}
