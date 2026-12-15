package app.filterspike

import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import android.view.ContextThemeWrapper
import com.google.android.material.button.MaterialButton
import com.google.android.material.checkbox.MaterialCheckBox
import android.view.WindowManager.LayoutParams as LP

/**
 * The protected-screen question (user, 15 Dec 2026). Some screens forbid screenshots (FLAG_SECURE:
 * WhatsApp's profile photo viewer, view-once media, Chrome's incognito tabs, Netflix), so the
 * classifier never sees them. Instead of silently showing them, the whole screen is covered at once
 * and the user is asked whether to show it. "Don't ask again" is remembered per kind of screen
 * ([kindKey]), so answering it for WhatsApp profiles does not silence it for incognito tabs.
 *
 * One full-screen, touchable TYPE_ACCESSIBILITY_OVERLAY window, added on [show] and removed on [hide].
 * Not focusable, so the system back key and back gesture still reach the app underneath.
 * Main thread only.
 */
class SecureGate(context: Context) {

    private val ctx = ContextThemeWrapper(context, R.style.Theme_Filter)
    private val wm = context.getSystemService(WindowManager::class.java)
    private val d = context.resources.displayMetrics.density

    private val title = TextView(ctx).apply {
        setTextColor(ctx.getColor(R.color.ink))
        textSize = 20f
        textDirection = View.TEXT_DIRECTION_FIRST_STRONG_RTL
        textAlignment = View.TEXT_ALIGNMENT_VIEW_START
        text = ctx.getString(R.string.secure_title)
    }
    private val body = TextView(ctx).apply {
        setTextColor(ctx.getColor(R.color.ink_muted))
        textSize = 15f
        setLineSpacing(0f, 1.2f)
        textDirection = View.TEXT_DIRECTION_FIRST_STRONG_RTL
        textAlignment = View.TEXT_ALIGNMENT_VIEW_START
    }
    private val dontAsk = MaterialCheckBox(ctx).apply {
        setTextColor(ctx.getColor(R.color.ink))
        textSize = 15f
    }
    private val showBtn = MaterialButton(ctx, null, com.google.android.material.R.attr.materialButtonOutlinedStyle).apply {
        text = ctx.getString(R.string.secure_show)
    }
    private val backBtn = MaterialButton(ctx).apply { text = ctx.getString(R.string.secure_back) }

    private lateinit var card: LinearLayout
    private val root = FrameLayout(ctx).apply {
        setBackgroundColor(Color.BLACK)
        layoutDirection = View.LAYOUT_DIRECTION_LOCALE
        val p = (20 * d).toInt()
        card = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(p, p, p, p)
            background = GradientDrawable().apply {
                cornerRadius = 24 * d; setColor(ctx.getColor(R.color.surface_raised))
            }
            addView(title)
            addView(body, LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = (10 * d).toInt() })
            addView(dontAsk, LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = (12 * d).toInt() })
            val row = LinearLayout(ctx).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.END
                addView(showBtn, LinearLayout.LayoutParams(WRAP, WRAP))
                addView(backBtn, LinearLayout.LayoutParams(WRAP, WRAP).apply { marginStart = (10 * d).toInt() })
            }
            addView(row, LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = (12 * d).toInt() })
        }
        addView(card, FrameLayout.LayoutParams(MATCH, WRAP, Gravity.CENTER).apply {
            leftMargin = (24 * d).toInt(); rightMargin = leftMargin
        })
        // The black area eats taps too: nothing behind a protected screen should be operable blind.
        isClickable = true
    }

    private val params = LP(
        LP.MATCH_PARENT, LP.MATCH_PARENT, LP.TYPE_ACCESSIBILITY_OVERLAY,
        LP.FLAG_NOT_FOCUSABLE or LP.FLAG_LAYOUT_IN_SCREEN or LP.FLAG_LAYOUT_NO_LIMITS,
        PixelFormat.OPAQUE
    ).apply {
        gravity = Gravity.TOP or Gravity.START
        fitInsetsTypes = 0
        layoutInDisplayCutoutMode = LP.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
    }

    private var attached = false
    /** The kind of screen the open question is about. */
    var key: String? = null
        private set
    val isShown get() = attached
    /** The question is on screen (not only the black cover of [cover]). */
    var asking = false
        private set

    /**
     * Black cover only, no question: a screen that may be protected just opened and its first
     * capture has not answered yet. Either [show] (refused) or [hide] (captured fine) follows.
     */
    fun cover(key: String) {
        this.key = key
        asking = false
        card.visibility = View.GONE
        attach()
    }

    /**
     * Covers the screen and asks. [kindName] is the human name of the kind ("a WhatsApp profile
     * photo"); [onAnswer] gets show = true/false and whether to remember it for this kind.
     */
    fun show(key: String, kindName: String, onAnswer: (show: Boolean, remember: Boolean) -> Unit) {
        this.key = key
        body.text = ctx.getString(R.string.secure_body, kindName)
        dontAsk.text = ctx.getString(R.string.secure_dont_ask, kindName)
        dontAsk.isChecked = false
        showBtn.setOnClickListener { onAnswer(true, dontAsk.isChecked) }
        backBtn.setOnClickListener { onAnswer(false, dontAsk.isChecked) }
        asking = true
        card.visibility = View.VISIBLE
        attach()
    }

    private fun attach() {
        if (!attached) {
            runCatching { wm.addView(root, params) }.onSuccess { attached = true }
        }
    }

    fun hide() {
        key = null
        asking = false
        if (!attached) return
        runCatching { wm.removeView(root) }
        attached = false
    }

    private companion object {
        const val MATCH = ViewGroup.LayoutParams.MATCH_PARENT
        const val WRAP = ViewGroup.LayoutParams.WRAP_CONTENT
    }
}
