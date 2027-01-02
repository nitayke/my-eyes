package app.filterspike

import android.content.Context

enum class VeilMode { OFF, SMART, ALWAYS }
enum class CaptureMode { AUTO, DISPLAY_ONLY }
enum class TilingMode { REGIONS, FULL_SCREEN }
/**
 * How sure the classifier must be before it covers (spec 3.3.9.1): one of three threshold sets calibrated per model
 * (ModestyThresholds). Order = the settings control, left to right in reading order.
 */
enum class Sensitivity { RELAXED, BALANCED, STRICT }
/** Who marks photo cells for PhotoRegions: its colour rules, the photo-cell map model (CellMap), or both. */
enum class RegionFinder { RULES, MODEL, UNION }

/** Spike settings, shared by the activity and the service (same process). */
class Prefs(context: Context) {
    private val sp = context.getSharedPreferences("spike", Context.MODE_PRIVATE)

    /**
     * OFF by default since 5 Dec 2026: covers follow scrolling content and new photos are covered
     * after they are classified (the full-screen veil on every touch annoyed the user). ALWAYS
     * brings back the old cover-before-classify behavior (veil on every motion, no tracking).
     */
    var veilMode: VeilMode
        get() = VeilMode.valueOf(sp.getString("veil", VeilMode.OFF.name)!!)
        set(v) = sp.edit().putString("veil", v.name).apply()

    var captureMode: CaptureMode
        get() = CaptureMode.valueOf(sp.getString("capture", CaptureMode.AUTO.name)!!)
        set(v) = sp.edit().putString("capture", v.name).apply()

    /** REGIONS: tile only photo-like areas (PhotoRegions). FULL_SCREEN: 2 full-width tiles. */
    var tiling: TilingMode
        get() = TilingMode.valueOf(sp.getString("tiling", TilingMode.REGIONS.name)!!)
        set(v) = sp.edit().putString("tiling", v.name).apply()

    /**
     * Photo-cell source for PhotoRegions. Default: the cell map model in both flavors (user, 7 Dec 2026: its test misses
     * are drawn profile icons and cut strips, no photo of a person; ml/RESULTS.md). The colour rules stay as a fallback
     * when the model fails to load, and RULES / UNION stay selectable in the spike's debug panel.
     */
    var regionFinder: RegionFinder
        get() = sp.getString("regionFinder", null)?.let { runCatching { RegionFinder.valueOf(it) }.getOrNull() }
            ?: RegionFinder.MODEL
        set(v) = sp.edit().putString("regionFinder", v.name).apply()

    /**
     * Exposure-scale classifier on photo regions (docs/ml-modesty-plan.md section 4):
     * 1 = nudity only (men too), 2 = also revealing (the default), 3 = extended. The exact definitions are
     * internal (docs/labeling-guide.md). There is no level 0: the classifier is the only model. Level 4 (every
     * woman) and the "men" switch were dropped (user, 23 Dec 2026): a saved 4 reads as 3.
     */
    var modestyLevel: Int
        get() = sp.getInt("modestyLevel", 2).coerceIn(1, 3)
        set(v) = sp.edit().putInt("modestyLevel", v).apply()

    /** The user picked a level, or answered home's one-time question about the level the app came with. */
    var levelChosen: Boolean
        get() = sp.getBoolean("levelChosen", false) || sp.contains("modestyLevel")
        set(v) = sp.edit().putBoolean("levelChosen", v).apply()

    /**
     * The user accepted the prominent disclosure (spec 8.4.2). Until then the service does
     * nothing. The spike flavor (internal testing) does not ask.
     */
    var consented: Boolean
        get() = !BuildConfig.REQUIRE_CONSENT || sp.getBoolean("consented", false)
        set(v) = sp.edit().putBoolean("consented", v).putLong("consentedAt", System.currentTimeMillis()).apply()

    /** The animated first-launch welcome ([WelcomeActivity]) was shown once. */
    var welcomeSeen: Boolean
        get() = sp.getBoolean("welcomeSeen", false)
        set(v) = sp.edit().putBoolean("welcomeSeen", v).apply()

    /** The user chose "later" on setup step 3 (battery); the folded battery card on home still reminds. */
    var batteryStepLater: Boolean
        get() = sp.getBoolean("batteryStepLater", false)
        set(v) = sp.edit().putBoolean("batteryStepLater", v).apply()

    /** Fallback when Xiaomi's hidden Autostart AppOps check returns null: marked once the user opens the Autostart list from the guide. */
    var autostartConfirmed: Boolean
        get() = sp.getBoolean("autostartConfirmed", false)
        set(v) = sp.edit().putBoolean("autostartConfirmed", v).apply()

    /**
     * When the accessibility guide last sent the user to Settings (epoch ms, 0 = not pending). The service,
     * once switched on, brings the home screen back if this is recent (HyperOS needs 3 "back" presses).
     */
    var a11yGuideOpenedAt: Long
        get() = sp.getLong("a11yGuideOpenedAt", 0L)
        set(v) = sp.edit().putLong("a11yGuideOpenedAt", v).apply()

    /** When our own "turn off" last opened Settings (epoch ms): whoever turns the filter off there needs no [StopNotice]. */
    var turnOffAt: Long
        get() = sp.getLong("turnOffAt", 0L)
        set(v) = sp.edit().putLong("turnOffAt", v).apply()

    /** [StopNotice] was shown for the current stop, or is not needed for it. */
    var stopTold: Boolean
        get() = sp.getBoolean("stopTold", false)
        set(v) = sp.edit().putBoolean("stopTold", v).apply()

    /** Home asked once whether to say it when the filter stops (Android 13+ needs the user's permission). */
    var noticeAsked: Boolean
        get() = sp.getBoolean("noticeAsked", false)
        set(v) = sp.edit().putBoolean("noticeAsked", v).apply()

    /** Home offered once (after setup) to set up the optional family Private DNS (spec 4.2.6). */
    var dnsAsked: Boolean
        get() = sp.getBoolean("dnsAsked", false)
        set(v) = sp.edit().putBoolean("dnsAsked", v).apply()

    /** Cover sensitivity (spec 3.3.9.1). BALANCED = the model's default thresholds. */
    var sensitivity: Sensitivity
        get() = sp.getString("sensitivity", null)?.let { runCatching { Sensitivity.valueOf(it) }.getOrNull() }
            ?: Sensitivity.BALANCED
        set(v) = sp.edit().putString("sensitivity", v.name).apply()

    /** Covers show a heavy blur of the hidden photo (default) instead of a plain opaque block. */
    var blurCovers: Boolean
        get() = sp.getBoolean("blurCovers", true)
        set(v) = sp.edit().putBoolean("blurCovers", v).apply()

    /**
     * Big covers get the eye button that shows the photo under them (user, 24 Dec 2026; on by default). Off: covers
     * have no button at all, for people who would rather not have the temptation.
     */
    var revealButton: Boolean
        get() = sp.getBoolean("revealButton", true)
        set(v) = sp.edit().putBoolean("revealButton", v).apply()

    /** The first eye on a cover was explained once ([Overlay]). */
    var eyeHintShown: Boolean
        get() = sp.getBoolean("eyeHintShown", false)
        set(v) = sp.edit().putBoolean("eyeHintShown", v).apply()

    /**
     * Short-video feeds: move on to the next video when the current one is covered.
     * Off by default in every flavor (user, 23 Dec 2026), which also matches the Play Accessibility
     * disclosure ("does not perform actions for you"); opt-in in settings.
     */
    var autoSkip: Boolean
        get() = sp.getBoolean("autoSkip", false)
        set(v) = sp.edit().putBoolean("autoSkip", v).apply()

    /** Draw class names and scores on the rectangles (testing only). */
    var debugLabels: Boolean
        get() = BuildConfig.DEBUG_TOOLS && sp.getBoolean("debugLabels", false)
        set(v) = sp.edit().putBoolean("debugLabels", v).apply()

    /** React to finger-down (ACTION_OUTSIDE) before the first scroll event arrives. */
    var touchTrigger: Boolean
        get() = sp.getBoolean("touchTrigger", true)
        set(v) = sp.edit().putBoolean("touchTrigger", v).apply()

    private val excludedAdded: Set<String> get() = sp.getStringSet("exclAdded", null)?.toSet() ?: emptySet()
    private val excludedRemoved: Set<String> get() = sp.getStringSet("exclRemoved", null)?.toSet() ?: emptySet()

    /** Apps the user does not filter ([ExcludedApps]); the fixed bank/government list is not part of it. */
    val excludedApps: Set<String> get() = ExcludedApps.effective(excludedAdded, excludedRemoved)

    /** The user changed the default list (offer "back to the default list"). */
    val excludedAppsEdited: Boolean get() = excludedAdded.isNotEmpty() || excludedRemoved.isNotEmpty()

    fun setAppExcluded(pkg: String, exclude: Boolean) {
        val (added, removed) = ExcludedApps.withChange(excludedAdded, excludedRemoved, pkg, exclude)
        sp.edit().putStringSet("exclAdded", added).putStringSet("exclRemoved", removed).apply()
    }

    fun resetExcludedApps() = sp.edit().remove("exclAdded").remove("exclRemoved").apply()

    /**
     * Remembered answers to the protected-screen question ([SecureGate]), per kind of screen:
     * true = show it without asking, false = go back without asking, null = ask.
     */
    fun secureAnswer(key: String, keyOf: (String) -> String): Boolean? = secureAnswerIn(
        sp.all.entries.mapNotNull { (k, v) -> if (k.startsWith("secure:") && v is Boolean) k.removePrefix("secure:") to v else null }.toMap(),
        key, keyOf,
    )

    fun setSecureAnswer(kind: String, show: Boolean) = sp.edit().putBoolean("secure:$kind", show).apply()

    val hasSecureAnswers: Boolean get() = sp.all.keys.any { it.startsWith("secure:") }

    /** "Ask me again" in settings: forget every remembered answer. */
    fun clearSecureAnswers() {
        val e = sp.edit()
        sp.all.keys.filter { it.startsWith("secure:") }.forEach { e.remove(it) }
        e.apply()
    }

}

/**
 * The remembered answer for [key]. Answers used to be kept per screen class (until 28 Dec 2026): those that belong to the
 * same question ([keyOf]) still hold, as long as they agree.
 */
internal fun secureAnswerIn(saved: Map<String, Boolean>, key: String, keyOf: (String) -> String): Boolean? =
    saved[key] ?: saved.filterKeys { keyOf(it) == key }.values.distinct().singleOrNull()
