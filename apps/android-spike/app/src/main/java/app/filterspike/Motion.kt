package app.filterspike

import android.animation.ValueAnimator
import android.text.SpannableString
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.core.graphics.ColorUtils
import androidx.core.view.animation.PathInterpolatorCompat

/** Shared screen motion: staggered entrances, counters that roll up, words that light up in turn. */
object Motion {
    /** Soft "ease out" used for every entrance. */
    val EASE = PathInterpolatorCompat.create(0.16f, 1f, 0.3f, 1f)!!

    val enabled: Boolean get() = ValueAnimator.areAnimatorsEnabled()

    /** Rises and fades in each visible child of [group] in turn. */
    fun stagger(group: ViewGroup, startMs: Long = 0, stepMs: Long = 70, rise: Float = 28f) {
        var delay = startMs
        for (i in 0 until group.childCount) {
            val v = group.getChildAt(i)
            if (v.visibility != View.VISIBLE) continue
            enter(v, delay, rise)
            delay += stepMs
        }
    }

    fun enter(v: View, delayMs: Long, rise: Float = 28f, durationMs: Long = 700) {
        if (!enabled) return
        v.alpha = 0f
        v.translationY = rise * v.resources.displayMetrics.density
        v.animate().alpha(1f).translationY(0f).setStartDelay(delayMs).setDuration(durationMs)
            .setInterpolator(EASE).start()
    }

    /** Counts a number up from [from] to [to] (integers, no grouping). */
    fun countUp(tv: TextView, from: Int, to: Int, durationMs: Long = 1100, delayMs: Long = 0) {
        if (!enabled || from == to) { tv.text = to.toString(); return }
        tv.text = from.toString()
        ValueAnimator.ofInt(from, to).apply {
            duration = durationMs; startDelay = delayMs; interpolator = EASE
            addUpdateListener { tv.text = (it.animatedValue as Int).toString() }
            start()
        }
    }

    /**
     * Shows [text] with every word dim, then lights the words one by one (each fades from dim to
     * the text colour). Calls [done] after the last word.
     */
    fun revealWords(tv: TextView, text: CharSequence, dim: Int, bright: Int, delayMs: Long = 0,
                    perWordMs: Long = 110, done: () -> Unit = {}) {
        val words = Regex("\\S+").findAll(text).map { it.range }.toList()
        if (!enabled || words.isEmpty()) { tv.text = text; tv.setTextColor(bright); done(); return }
        val span = SpannableString(text)
        val spans = words.map { r ->
            MutableColorSpan(dim).also { span.setSpan(it, r.first, r.last + 1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE) }
        }
        tv.setText(span, TextView.BufferType.SPANNABLE)
        val fade = 420L
        val total = perWordMs * (words.size - 1) + fade
        ValueAnimator.ofFloat(0f, total.toFloat()).apply {
            duration = total; startDelay = delayMs; interpolator = null
            addUpdateListener { a ->
                val ms = a.animatedValue as Float
                spans.forEachIndexed { i, s ->
                    val p = ((ms - i * perWordMs) / fade).coerceIn(0f, 1f)
                    s.color = ColorUtils.blendARGB(dim, bright, p)
                }
                tv.invalidate()
            }
            addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: android.animation.Animator) = done()
            })
            start()
        }
    }

    private class MutableColorSpan(var color: Int) : ForegroundColorSpan(color) {
        override fun updateDrawState(tp: android.text.TextPaint) { tp.color = color }
        override fun getForegroundColor() = color
    }
}
