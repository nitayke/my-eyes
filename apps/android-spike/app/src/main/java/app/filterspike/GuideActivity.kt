package app.filterspike

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import androidx.compose.ui.res.stringResource
import app.filterspike.ui.screens.GuideKind
import app.filterspike.ui.screens.GuideScreen
import app.filterspike.ui.theme.NiTheme

/**
 * A short guide ([GuideScreen]) right before a system settings screen: what to tap there and why.
 * Accessibility comes after the disclosure's "agree" (never before it, spec 8.4.2); battery, and then Autostart on
 * Xiaomi phones, are setup step 3 and the home battery card; restart is for a service that is on but does not run.
 * "Open" launches the settings screen and closes the guide, so "back" from settings lands on home, which shows the next step.
 */
class GuideActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
        )
        super.onCreate(savedInstanceState)
        val kind = runCatching { GuideKind.valueOf(intent.getStringExtra(EXTRA_KIND) ?: "") }
            .getOrDefault(GuideKind.Accessibility)
        val prefs = Prefs(this)
        val background = kind == GuideKind.Battery || kind == GuideKind.Autostart
        val inSetup = if (background) !prefs.batteryStepLater else !Stats.everActive(this)
        val autostartLeft = Ui.autostartAllowed(this) == false
        setContent {
            NiTheme {
                GuideScreen(
                    kind = kind,
                    serviceLabel = stringResource(R.string.service_label),
                    inSetup = inSetup,
                    xiaomi = Ui.isXiaomi,
                    autostartLeft = autostartLeft,
                    onOpen = {
                        when (kind) {
                            GuideKind.Accessibility, GuideKind.Restart -> {
                                prefs.a11yGuideOpenedAt = System.currentTimeMillis()
                                Ui.openAccessibilitySettings(this)
                            }
                            GuideKind.Battery -> Ui.openBatterySettings(this)
                            GuideKind.Autostart -> Ui.openAutostartSettings(this)
                        }
                        finish()
                    },
                    onNotNow = {
                        if (background) prefs.batteryStepLater = true
                        finish()
                        @Suppress("DEPRECATION")
                        overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out)
                    },
                )
            }
        }
    }

    companion object {
        private const val EXTRA_KIND = "kind"

        fun open(a: Activity, kind: GuideKind) {
            a.startActivity(Intent(a, GuideActivity::class.java).putExtra(EXTRA_KIND, kind.name))
            @Suppress("DEPRECATION")
            a.overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out)
        }
    }
}
