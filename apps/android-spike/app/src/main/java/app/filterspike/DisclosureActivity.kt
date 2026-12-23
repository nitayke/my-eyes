package app.filterspike

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import app.filterspike.ui.screens.DisclosureScreen
import app.filterspike.ui.screens.GuideKind
import app.filterspike.ui.theme.NiTheme

/**
 * Prominent disclosure (Play User Data policy for the AccessibilityService API, spec 8.4.2).
 * Shown in the app, before the user is sent to accessibility settings, and requires an explicit
 * "agree". Declining keeps the service idle. The text is the `disclosure_*` strings. Opened by the
 * welcome's button and by the home screen's main button.
 */
class DisclosureActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
        )
        super.onCreate(savedInstanceState)
        val prefs = Prefs(this)
        setContent {
            NiTheme {
                DisclosureScreen(
                    showMetrics = DailyMetrics.available,
                    onAgree = { metrics ->
                        prefs.consented = true
                        // Its own choice: the switch on this screen, on by default (spec 6.2.8).
                        DailyMetrics.setConsent(this, metrics)
                        // The service may already be on (switched on in Settings first): start it now.
                        FilterService.instance?.onConsentChanged()
                        // Next: the guide to the accessibility switch (it opens the settings itself).
                        GuideActivity.open(this@DisclosureActivity, GuideKind.Accessibility)
                        finish()
                    },
                    onDecline = {
                        finish()
                        @Suppress("DEPRECATION")
                        overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out)
                    },
                )
            }
        }
    }

    companion object {
        fun open(a: Activity) {
            a.startActivity(Intent(a, DisclosureActivity::class.java))
            // A soft cross-fade instead of the system's slide.
            @Suppress("DEPRECATION")
            a.overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out)
        }
    }
}
