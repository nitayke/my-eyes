package app.filterspike

import android.os.Bundle
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import app.filterspike.ui.screens.WelcomeScreen
import app.filterspike.ui.theme.NiTheme

/**
 * First launch only (then [Prefs.welcomeSeen]): a short opening ([WelcomeScreen]). "Start" goes straight to
 * the disclosure (setup step 1), or home where no consent is needed (spike); "back" goes home.
 */
class WelcomeActivity : AppCompatActivity() {

    private var finished = false

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
        )
        super.onCreate(savedInstanceState)
        setContent {
            NiTheme {
                BackHandler { done(next = false) }
                WelcomeScreen(onStart = { done(next = true) })
            }
        }
    }

    private fun done(next: Boolean) {
        if (finished) return
        finished = true
        val prefs = Prefs(this)
        prefs.welcomeSeen = true
        if (next && !prefs.consented) DisclosureActivity.open(this)
        finish()
        @Suppress("DEPRECATION")
        overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out)
    }
}
