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
 * "Open" keeps the guide on the back stack so a user who gets lost in Settings returns to the instructions;
 * once the step is done, [onResume] closes the guide automatically so they land on home.
 */
class GuideActivity : AppCompatActivity() {

    private var kind: GuideKind = GuideKind.Accessibility
    private var openedSettings = false

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
        )
        super.onCreate(savedInstanceState)
        openedSettings = savedInstanceState?.getBoolean(STATE_OPENED, false) ?: false
        kind = runCatching { GuideKind.valueOf(intent.getStringExtra(EXTRA_KIND) ?: "") }
            .getOrDefault(GuideKind.Accessibility)
        val prefs = Prefs(this)
        val background = kind == GuideKind.Battery || kind == GuideKind.Autostart
        val inSetup = if (background) !prefs.batteryStepLater else !Stats.everActive(this)
        val autostartLeft = HomeStatus.backgroundStep(batteryFree = true, autostart = Ui.autostartAllowed(this), xiaomi = Ui.isXiaomi, autostartConfirmed = prefs.autostartConfirmed) == BackgroundStep.Autostart
        setContent {
            NiTheme {
                GuideScreen(
                    kind = kind,
                    serviceLabel = stringResource(R.string.service_label),
                    inSetup = inSetup,
                    xiaomi = Ui.isXiaomi,
                    samsung = Ui.isSamsung,
                    autostartLeft = autostartLeft,
                    onOpen = {
                        openedSettings = true
                        when (kind) {
                            GuideKind.Accessibility, GuideKind.Restart -> {
                                prefs.a11yGuideOpenedAt = System.currentTimeMillis()
                                Ui.openAccessibilitySettings(this)
                            }
                            GuideKind.Battery -> Ui.openBatterySettings(this)
                            GuideKind.Autostart -> {
                                if (Ui.autostartAllowed(this) == null) prefs.autostartConfirmed = true
                                Ui.openAutostartSettings(this)
                            }
                        }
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

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putBoolean(STATE_OPENED, openedSettings)
    }

    override fun onResume() {
        super.onResume()
        if (openedSettings && isStepDone()) finish()
    }

    private fun isStepDone(): Boolean = when (kind) {
        GuideKind.Accessibility -> Ui.isServiceEnabled(this)
        GuideKind.Restart -> FilterService.instance != null
        GuideKind.Battery -> Ui.isIgnoringBatteryOptimizations(this)
        GuideKind.Autostart -> Ui.autostartAllowed(this)?.let { it } ?: Prefs(this).autostartConfirmed
    }

    companion object {
        private const val EXTRA_KIND = "kind"
        private const val STATE_OPENED = "opened"

        fun open(a: Activity, kind: GuideKind) {
            a.startActivity(Intent(a, GuideActivity::class.java).putExtra(EXTRA_KIND, kind.name))
            @Suppress("DEPRECATION")
            a.overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out)
        }
    }
}
