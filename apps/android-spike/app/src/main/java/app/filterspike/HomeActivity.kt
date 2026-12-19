package app.filterspike

import android.content.Intent
import android.content.SharedPreferences
import android.net.Uri
import android.os.Bundle
import android.widget.LinearLayout
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.core.graphics.drawable.toBitmap
import java.text.Collator
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import androidx.compose.ui.viewinterop.AndroidView
import app.filterspike.ui.screens.FilterStatus
import app.filterspike.ui.screens.GuideKind
import app.filterspike.ui.screens.HomeActions
import app.filterspike.ui.screens.HomeScreen
import app.filterspike.ui.screens.HomeUiState
import app.filterspike.ui.screens.InstalledApp
import app.filterspike.ui.theme.NiTheme

/**
 * Launcher screen ([HomeScreen], Compose): the lens with the filter's status, the setup steps while it is
 * off, today's numbers ([Stats]), level, options, the scroll cover, privacy and licenses. All text comes
 * from string resources, so a new language is only a values-xx folder. First launch opens
 * [WelcomeActivity] on top. The spike flavor adds a link to the old measurement panel ([MainActivity]);
 * the collector flavor adds its report card through [FlavorHooks] (plain Views inside the Compose screen).
 */
class HomeActivity : AppCompatActivity() {

    private lateinit var prefs: Prefs
    private var uiState by mutableStateOf<HomeUiState?>(null)
    /** The lens lights up once on the first open after the welcome (if any). */
    private var introPending = true
    private var playIntro by mutableStateOf(false)
    private val statsListener = SharedPreferences.OnSharedPreferenceChangeListener { _, _ ->
        runOnUiThread { refresh() }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
        )
        super.onCreate(savedInstanceState)
        prefs = Prefs(this)
        introPending = savedInstanceState == null
        refresh()

        val actions = HomeActions(
            onMainAction = ::mainAction,
            onTurnOff = { Ui.openAccessibilitySettings(this) },
            onBatterySettings = { GuideActivity.open(this, GuideKind.Battery) },
            onBatteryLater = { prefs.batteryStepLater = true; refresh() },
            onLevel = { prefs.modestyLevel = it; refresh() },
            onBlockMen = { prefs.blockMen = it; refresh() },
            onBlurCovers = { prefs.blurCovers = it; refresh() },
            onAutoSkip = { prefs.autoSkip = it; refresh() },
            onSecureReset = { prefs.clearSecureAnswers(); refresh() },
            onVeilMode = { prefs.veilMode = VeilMode.entries[it]; refresh() },
            onSensitivity = { prefs.sensitivity = Sensitivity.entries[it]; refresh() },
            onPrivacyPolicy = {
                runCatching { startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(PRIVACY_POLICY_URL))) }
            },
            onWithdraw = {
                prefs.consented = false
                DailyMetrics.setConsent(this, false)
                FilterService.instance?.onConsentChanged()
                refresh()
            },
            onSpikePanel = { startActivity(Intent(this, MainActivity::class.java)) },
            onMetrics = { DailyMetrics.setConsent(this, it); refresh() },
            metricsLastSent = { DailyMetrics.lastSent(this) },
            metricsPreview = { DailyMetrics.previewToday(this) },
            loadApps = ::loadApps,
            loadIcon = ::loadIcon,
            onAppExcluded = { pkg, exclude -> prefs.setAppExcluded(pkg, exclude); refresh() },
            onExcludedReset = { prefs.resetExcludedApps(); refresh() },
        )

        setContent {
            NiTheme {
                val state = uiState ?: return@NiTheme
                HomeScreen(
                    state = state,
                    actions = actions,
                    playIntro = playIntro,
                    flavorSlot = {
                        // Spike only (collector was merged into spike on 17 Dec 2026): its report card is
                        // plain Views; play adds nothing.
                        if (BuildConfig.FLAVOR == "spike") AndroidView(
                            modifier = Modifier.fillMaxWidth(),
                            factory = { ctx ->
                                LinearLayout(ctx).apply {
                                    orientation = LinearLayout.VERTICAL
                                    FlavorHooks.onHomeCreate(this@HomeActivity, this)
                                }
                            },
                        )
                    },
                )
            }
        }

        if (introPending && !prefs.welcomeSeen) {
            startActivity(Intent(this, WelcomeActivity::class.java))
            @Suppress("DEPRECATION")
            overridePendingTransition(0, 0)
        }
    }

    override fun onResume() {
        super.onResume()
        if (prefs.consented) FilterService.instance?.onConsentChanged()
        if (introPending && prefs.welcomeSeen) {
            introPending = false
            playIntro = Motion.enabled
        }
        refresh()
        Stats.prefs(this).registerOnSharedPreferenceChangeListener(statsListener)
        FlavorHooks.onHomeResume(this)
        DailyMetrics.send(this)
    }

    override fun onPause() {
        super.onPause()
        Stats.prefs(this).unregisterOnSharedPreferenceChangeListener(statsListener)
    }

    private fun status(): FilterStatus = when {
        prefs.isBetaExpired() -> FilterStatus.BetaExpired
        !prefs.consented -> FilterStatus.NoConsent
        !Ui.isServiceEnabled(this) -> FilterStatus.ServiceOff
        FilterService.instance == null -> FilterStatus.ServiceKilled
        else -> FilterStatus.Running
    }

    private fun mainAction() {
        when (status()) {
            FilterStatus.NoConsent -> {
                startActivity(Intent(this, DisclosureActivity::class.java))
                // A soft cross-fade (like the welcome's exit) instead of the system's slide.
                @Suppress("DEPRECATION")
                overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out)
            }
            FilterStatus.ServiceOff -> GuideActivity.open(this, GuideKind.Accessibility)
            FilterStatus.ServiceKilled -> Ui.openAccessibilitySettings(this)
            FilterStatus.Running, FilterStatus.BetaExpired -> {}
        }
    }

    /** Reads everything the screen shows; Compose redraws what changed. */
    private fun refresh() {
        uiState = HomeUiState(
            status = status(),
            level = prefs.modestyLevel,
            coveredToday = Stats.coveredToday(this),
            streak = Stats.streak(this),
            batteryRestricted = Ui.backgroundRestricted(this),
            batteryStepLater = prefs.batteryStepLater,
            showWithdraw = BuildConfig.REQUIRE_CONSENT && prefs.consented,
            showPrivacyPolicy = PRIVACY_POLICY_URL.isNotEmpty(),
            showSpikePanel = BuildConfig.DEBUG_TOOLS,
            blockMen = prefs.blockMen,
            blurCovers = prefs.blurCovers,
            autoSkip = prefs.autoSkip,
            hasSecureAnswers = prefs.hasSecureAnswers,
            veilMode = prefs.veilMode.ordinal,
            sensitivity = prefs.sensitivity.ordinal,
            versionName = BuildConfig.VERSION_NAME,
            showMetrics = DailyMetrics.available,
            metricsOn = DailyMetrics.consented(this),
            excludedApps = prefs.excludedApps,
            excludedEdited = prefs.excludedAppsEdited,
        )
    }

    /**
     * Every app in the app drawer except ours, plus the home screen app(s) (e.g. `com.miui.home`, which has no drawer
     * icon; filtered by default, user 16 Dec 2026, since Google Discover lives there on some phones), with icons,
     * sorted by name. Apps on the fixed bank/government list (always unfiltered, spec 3.2.4) come marked locked. Needs
     * the LAUNCHER and HOME `<queries>` entries in the manifest (no permission).
     */
    private suspend fun loadApps(): List<InstalledApp> = withContext(Dispatchers.Default) {
        val pm = packageManager
        val collator = Collator.getInstance()
        @Suppress("DEPRECATION")
        fun query(category: String) = pm.queryIntentActivities(Intent(Intent.ACTION_MAIN).addCategory(category), 0)
            .map { it.activityInfo.applicationInfo }
        // Settings' FallbackHome also answers HOME: keep only real home screens.
        val homes = query(Intent.CATEGORY_HOME).filter { !FilterService.isExcludedPackage(it.packageName) }
            .distinctBy { it.packageName }
        val homePkgs = homes.map { it.packageName }.toSet()
        val homeTitle = getString(R.string.excluded_home_label)
        (homes + query(Intent.CATEGORY_LAUNCHER))
            .distinctBy { it.packageName }
            .filter { !isOurApp(it.packageName) }
            .map { ai ->
                val name = pm.getApplicationLabel(ai).toString()
                InstalledApp(
                    pkg = ai.packageName,
                    // One home screen: just "Home screen"; several (an extra launcher installed): name each.
                    label = when {
                        ai.packageName !in homePkgs -> name
                        homePkgs.size == 1 -> homeTitle
                        else -> "$homeTitle \u00B7 $name"
                    },
                    locked = FilterService.isExcludedPackage(ai.packageName),
                )
            }
            .sortedWith { a, b -> collator.compare(a.label, b.label) }
    }

    /** Any flavor of this app (spike, play, collector): never listed, whichever one is open. */
    private fun isOurApp(pkg: String) = pkg == packageName || pkg == "app.filterspike" || pkg.startsWith("app.enay")

    private val iconCache = java.util.concurrent.ConcurrentHashMap<String, ImageBitmap>()

    private suspend fun loadIcon(pkg: String): ImageBitmap? = iconCache[pkg] ?: withContext(Dispatchers.Default) {
        val px = (40 * resources.displayMetrics.density).toInt()
        runCatching { packageManager.getApplicationIcon(pkg).toBitmap(px, px).asImageBitmap() }.getOrNull()
            ?.also { iconCache[pkg] = it }
    }

    companion object {
        /** Public URL of docs/play/privacy-policy (set once it is hosted). Empty hides the link. */
        const val PRIVACY_POLICY_URL = "https://nitayke.github.io/enay-app/privacy.html"
    }
}
