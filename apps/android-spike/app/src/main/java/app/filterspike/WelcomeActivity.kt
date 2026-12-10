package app.filterspike

import android.os.Bundle
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity

/**
 * First launch only (then [Prefs.welcomeSeen]): a short animated opening. The orb grows in dark,
 * a line lights up word by word, the orb ignites, then the headline and the button rise in.
 * Skippable at any moment; with the phone's animations off everything simply shows at once.
 */
class WelcomeActivity : AppCompatActivity() {

    private var finished = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_welcome)
        val root = findViewById<View>(R.id.root)
        Ui.padForSystemBars(root)
        Ui.applyLanguageDirection(root)

        val orb = findViewById<OrbView>(R.id.orb)
        val line = findViewById<TextView>(R.id.line)
        val title = findViewById<View>(R.id.title)
        val body = findViewById<View>(R.id.body)
        val start = findViewById<View>(R.id.start)

        start.setOnClickListener { done() }
        findViewById<View>(R.id.skip).setOnClickListener { done() }

        fun showRest() {
            if (isFinishing) return
            orb.setLit(true)
            if (Motion.enabled) orb.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
            for ((i, v) in listOf(title, body, start).withIndex()) {
                v.visibility = View.VISIBLE
                Motion.enter(v, 350L + i * 160L, rise = 20f, durationMs = 800)
            }
        }

        if (!Motion.enabled || savedInstanceState != null) {
            orb.setLit(true, now = true)
            listOf(title, body, start).forEach { it.visibility = View.VISIBLE }
            return
        }
        orb.playIntro(delayMs = 150)
        Motion.revealWords(line, getString(R.string.welcome_line), dim = getColor(R.color.ink_dim),
            bright = getColor(R.color.ink), delayMs = 900, perWordMs = 150) { showRest() }
    }

    private fun done() {
        if (finished) return
        finished = true
        Prefs(this).welcomeSeen = true
        finish()
        @Suppress("DEPRECATION")
        overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out)
    }

    @Deprecated("Back finishes the welcome like the button does.")
    override fun onBackPressed() {
        done()
    }
}
