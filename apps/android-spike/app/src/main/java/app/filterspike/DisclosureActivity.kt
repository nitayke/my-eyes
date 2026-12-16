package app.filterspike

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
 * "agree". Declining keeps the service idle. The text is the `disclosure_*` strings, in full.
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
                        // Its own choice, off unless the user turned it on here (spec 6.2.8).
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
}
