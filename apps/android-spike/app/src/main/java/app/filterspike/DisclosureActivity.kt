package app.filterspike

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import app.filterspike.ui.screens.DisclosureScreen
import app.filterspike.ui.screens.GuideKind
import app.filterspike.ui.screens.MetricsChoiceScreen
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
        val inSetup = !Stats.everActive(this)   // read once: agreeing starts a service that is already on
        setContent {
            NiTheme {
                var metricsPage by rememberSaveable { mutableStateOf(false) }
                if (metricsPage) MetricsChoiceScreen(inSetup) { metrics ->
                    DailyMetrics.setConsent(this, metrics)
                    next()
                } else DisclosureScreen(
                    inSetup = inSetup,
                    onAgree = {
                        prefs.consented = true
                        // The service may already be on (switched on in Settings first): start it now.
                        FilterService.instance?.onConsentChanged()
                        // The statistics are a separate choice on their own page (spec 6.2.8, Google's disclosure rules).
                        if (DailyMetrics.available) metricsPage = true else next()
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

    /**
     * Next: the guide to the accessibility switch (it opens the settings itself). With the switch already on (someone who agrees
     * again) its steps would turn the filter off, so back to home, which shows that it works.
     */
    private fun next() {
        if (!Ui.isServiceEnabled(this)) GuideActivity.open(this, GuideKind.Accessibility)
        finish()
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
