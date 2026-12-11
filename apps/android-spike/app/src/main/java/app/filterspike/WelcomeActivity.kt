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
 * First launch only (then [Prefs.welcomeSeen]): a short animated opening ([WelcomeScreen]).
 * Skippable at any moment; with the phone's animations off, or after a rotation, it shows at once.
 */
class WelcomeActivity : AppCompatActivity() {

    private var finished = false

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
        )
        super.onCreate(savedInstanceState)
        val playIntro = Motion.enabled && savedInstanceState == null
        setContent {
            NiTheme {
                BackHandler { done() }
                WelcomeScreen(playIntro = playIntro, onDone = ::done)
            }
        }
    }

    private fun done() {
        if (finished) return
        finished = true
        Prefs(this).welcomeSeen = true
        finish()
        @Suppress("DEPRECATION")
        overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out)
    }
}
