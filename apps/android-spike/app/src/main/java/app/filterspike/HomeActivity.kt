package app.filterspike

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.SharedPreferences
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.widget.LinearLayout
import android.widget.Toast
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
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
import java.time.ZoneId
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import androidx.compose.ui.viewinterop.AndroidView
import app.filterspike.ui.screens.GuideKind
import app.filterspike.ui.screens.HomeActions
import app.filterspike.ui.screens.HomeScreen
import app.filterspike.ui.screens.HomeUiState
import app.filterspike.ui.screens.InstalledApp
import app.filterspike.ui.theme.NiTheme

/**
 * Launcher screen ([HomeScreen], Compose): the lens with the filter's status ([HomeStatus]), the setup steps until it worked
 * once, today's numbers and the last check ([Stats]), level, options, the scroll cover, privacy and licenses. All text comes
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
    private val main = Handler(Looper.getMainLooper())
    private val recheck = Runnable { refresh() }
    /** Android's own question about notifications, after ours. Whatever the answer, it is asked once. */
    private val askNotify = registerForActivityResult(ActivityResultContracts.RequestPermission()) { refresh() }

    override fun onCreate(savedInstanceState: Bundle?) {
        Ui.edgeToEdge(this)
        super.onCreate(savedInstanceState)
        prefs = Prefs(this)
        introPending = savedInstanceState == null
        refresh()

        val actions = HomeActions(
            onMainAction = ::mainAction,
            onTurnOff = { prefs.turnOffAt = System.currentTimeMillis(); Ui.openAccessibilitySettings(this) },
            onBatterySettings = {
                val autostart = Ui.backgroundStep(this) == BackgroundStep.Autostart
                GuideActivity.open(this, if (autostart) GuideKind.Autostart else GuideKind.Battery)
            },
            onBatteryLater = { prefs.batteryStepLater = true; refresh() },
            onLevel = { prefs.modestyLevel = it; refresh() },
            onBlurCovers = { prefs.blurCovers = it; refresh() },
            onRevealButton = { prefs.revealButton = it; refresh() },
            onAutoSkip = { prefs.autoSkip = it; refresh() },
            onSecureReset = { prefs.clearSecureAnswers(); refresh() },
            onNotice = { yes ->
                prefs.noticeAsked = true
                if (yes && Build.VERSION.SDK_INT >= 33) askNotify.launch(Manifest.permission.POST_NOTIFICATIONS)
                refresh()
            },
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
            // On only through the consent page, which says what is sent; off at once.
            onMetrics = { on ->
                if (on) DisclosureActivity.open(this, metricsOnly = true) else DailyMetrics.setConsent(this, false)
                refresh()
            },
            metricsLastSent = { DailyMetrics.lastSent(this) },
            metricsPreview = { DailyMetrics.previewToday(this) },
            loadApps = ::loadApps,
            loadIcon = ::loadIcon,
            onAppExcluded = { pkg, exclude -> prefs.setAppExcluded(pkg, exclude); refresh() },
            onExcludedReset = { prefs.resetExcludedApps(); refresh() },
            onPrivateDnsOpen = { copyPrivateDns(openSettings = true) },
            onPrivateDnsCopy = { copyPrivateDns(openSettings = false) },
            onDnsAnswered = { prefs.dnsAsked = true; refresh() },
            onContact = ::writeToUs,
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
        if (savedInstanceState == null) turnOnAgain(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        turnOnAgain(intent)
    }

    /** Opened by [StopNotice]: on to the guide that turns the filter on again, unless it runs by now. */
    private fun turnOnAgain(from: Intent?) {
        if (from?.getBooleanExtra(StopNotice.EXTRA_TURN_ON, false) != true || FilterService.instance != null || !prefs.consented) return
        GuideActivity.open(this, if (Ui.isServiceEnabled(this)) GuideKind.Restart else GuideKind.Accessibility)
    }

    override fun onResume() {
        super.onResume()
        if (prefs.consented) FilterService.instance?.onConsentChanged()
        if (introPending && prefs.welcomeSeen) {
            introPending = false
            playIntro = Motion.enabled
        }
        // The service connected, or its model was loaded, failed or was closed.
        ModelState.onChange = { runOnUiThread { refresh() } }
        refresh()
        Stats.prefs(this).registerOnSharedPreferenceChangeListener(statsListener)
        FlavorHooks.onHomeResume(this)
        DailyMetrics.send(this)
        // Someone from before the consent page (0.6.6 and older): asked once, while the filter runs.
        if (DailyMetrics.available && !DailyMetrics.asked(this) && prefs.welcomeSeen && prefs.consented && FilterService.instance != null)
            DisclosureActivity.open(this, metricsOnly = true)
    }

    override fun onPause() {
        super.onPause()
        Stats.prefs(this).unregisterOnSharedPreferenceChangeListener(statsListener)
        ModelState.onChange = null
        main.removeCallbacks(recheck)
    }

    /** For how long this process has seen the service switched on but not running. */
    private fun downMs(): Long {
        val now = SystemClock.elapsedRealtime()
        if (FilterService.instance != null || !Ui.isServiceEnabled(this)) downSince = 0L
        else if (downSince == 0L) downSince = now
        return if (downSince == 0L) 0L else now - downSince
    }

    private fun status(): FilterStatus {
        val connected = FilterService.instance != null
        val comesBack = Ui.autostartAllowed(this) != false
        val down = downMs()
        val status = HomeStatus.status(prefs.consented, Ui.isServiceEnabled(this), connected, ModelState.ready, down, comesBack)
        // A service that does not come back sends no event: look again once, when the wait for it is over.
        main.removeCallbacks(recheck)
        // In the other states only the time of the last check gets old.
        main.postDelayed(recheck, if (status == FilterStatus.Starting && !connected) HomeStatus.patienceMs(comesBack) - down + 100L else REDRAW_MS)
        return status
    }

    /** The pinned main button, for the status it was drawn with. */
    private fun mainAction() {
        when (uiState?.status) {
            FilterStatus.NoConsent -> DisclosureActivity.open(this)
            FilterStatus.ServiceOff -> GuideActivity.open(this, GuideKind.Accessibility)
            FilterStatus.ServiceKilled, FilterStatus.ModelFailed -> GuideActivity.open(this, GuideKind.Restart)
            FilterStatus.Starting, FilterStatus.Running, null -> {}
        }
    }

    /**
     * Opens the phone's mail app with a mail to us: a subject, and what helps to understand a mistake (version, level, phone model).
     * The user reads it, changes it and sends it; nothing from the screen is in it. It invites a screenshot without personal details, attached by hand.
     */
    private fun writeToUs() {
        val address = getString(R.string.contact_email)
        val sensitivity = getString(
            when (prefs.sensitivity) {
                Sensitivity.RELAXED -> R.string.home_sensitivity_relaxed
                Sensitivity.BALANCED -> R.string.home_sensitivity_balanced
                Sensitivity.STRICT -> R.string.home_sensitivity_strict
            }
        )
        val subject = getString(R.string.contact_subject, getString(R.string.app_name))
        val body = getString(R.string.contact_body, BuildConfig.VERSION_NAME, prefs.modestyLevel, sensitivity,
            "${Build.MANUFACTURER} ${Build.MODEL}", Build.VERSION.RELEASE)
        val mail = Uri.parse("mailto:$address?subject=${Uri.encode(subject)}&body=${Uri.encode(body)}")
        runCatching { startActivity(Intent(Intent.ACTION_SENDTO, mail)) }.onFailure {
            Toast.makeText(this, getString(R.string.contact_no_mail_app, address), Toast.LENGTH_LONG).show()
        }
    }

    /** Copies the family Private DNS hostname (spec 4.2.6) and optionally opens system DNS settings. */
    private fun copyPrivateDns(openSettings: Boolean) {
        prefs.dnsAsked = true
        val host = getString(R.string.dns_host)
        val cm = getSystemService(ClipboardManager::class.java)
        cm?.setPrimaryClip(ClipData.newPlainText("Private DNS", host))
        Toast.makeText(this, getString(R.string.dns_copied, "\u2068$host\u2069"), Toast.LENGTH_SHORT).show()
        if (openSettings) Ui.openPrivateDnsSettings(this)
    }

    /** Reads everything the screen shows; Compose redraws what changed. */
    private fun refresh() {
        val today = Stats.today(this)
        val streak = Stats.streak(this)
        uiState = HomeUiState(
            status = status(),
            ranBefore = Stats.everActive(this),
            level = prefs.modestyLevel,
            askNotice = !prefs.noticeAsked && !StopNotice.mayNotify(this),
            askDns = !prefs.dnsAsked && (today.checked >= DNS_OFFER_MIN_CHECKED || streak >= 2),
            checkedToday = today.checked,
            coveredToday = today.covered,
            lastCheck = HomeStatus.sinceCheck(Stats.lastCheck(this), System.currentTimeMillis(), ZoneId.systemDefault()),
            streak = streak,
            background = Ui.backgroundStep(this),
            batteryStepLater = prefs.batteryStepLater,
            showWithdraw = BuildConfig.REQUIRE_CONSENT && prefs.consented,
            showPrivacyPolicy = PRIVACY_POLICY_URL.isNotEmpty(),
            showSpikePanel = BuildConfig.DEBUG_TOOLS,
            blurCovers = prefs.blurCovers,
            revealButton = prefs.revealButton,
            autoSkip = prefs.autoSkip,
            hasSecureAnswers = prefs.hasSecureAnswers,
            veilMode = prefs.veilMode.ordinal,
            sensitivity = prefs.sensitivity.ordinal,
            versionName = BuildConfig.VERSION_NAME,
            showMetrics = DailyMetrics.available,
            metricsOn = DailyMetrics.consented(this),
            excludedApps = prefs.excludedApps,
            excludedEdited = prefs.excludedAppsEdited,
            showContact = getString(R.string.contact_email).isNotEmpty(),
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
        /** How often the open screen is drawn again when nothing happens, for the time of the last check. */
        private const val REDRAW_MS = 60_000L

        /** Wait until the user has seen the filter work before offering the optional Private DNS setup (spec 4.2.6). */
        private const val DNS_OFFER_MIN_CHECKED = 10

        /** Public URL of docs/play/privacy-policy (set once it is hosted). Empty hides the link. */
        const val PRIVACY_POLICY_URL = "https://nitayke.github.io/enay-app/privacy.html"

        /** See [downMs]; 0 = it runs, or is switched off. Outlives the activity, so that reopening it does not restart the wait. */
        private var downSince = 0L
    }
}
