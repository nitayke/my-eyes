package app.filterspike

import android.content.Context

enum class VeilMode { OFF, SMART, ALWAYS }
enum class CaptureMode { AUTO, DISPLAY_ONLY }
enum class Level { BASIC, BALANCED }
enum class TilingMode { REGIONS, FULL_SCREEN }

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

    var level: Level
        get() = Level.valueOf(sp.getString("level", Level.BALANCED.name)!!)
        set(v) = sp.edit().putString("level", v.name).apply()

    /** REGIONS: tile only photo-like areas (PhotoRegions). FULL_SCREEN: 2 full-width tiles. */
    var tiling: TilingMode
        get() = TilingMode.valueOf(sp.getString("tiling", TilingMode.REGIONS.name)!!)
        set(v) = sp.edit().putString("tiling", v.name).apply()

    /**
     * Exposure-scale classifier on photo regions (docs/ml-modesty-plan.md section 4):
     * 0 = off (NudeNet only), 1 = explicit nudity only, 2 = swimwear and revealing,
     * 3 = also short sleeves / above the knee, 4 = every woman. NudeNet still runs as a safety net
     * until the classifier's nudity recall is shown to match it (docs/ml-modesty-plan.md).
     */
    var modestyLevel: Int
        // Without NudeNet (play flavor) level 0 would filter nothing at all, so it starts at 1.
        get() = sp.getInt("modestyLevel", 2).coerceAtLeast(if (BuildConfig.DEBUG_TOOLS) 0 else 1)
        set(v) = sp.edit().putInt("modestyLevel", v).apply()

    /**
     * The user accepted the prominent disclosure (spec 8.4.2). Until then the service does
     * nothing. The spike flavor (internal testing) does not ask.
     */
    var consented: Boolean
        get() = !BuildConfig.REQUIRE_CONSENT || sp.getBoolean("consented", false)
        set(v) = sp.edit().putBoolean("consented", v).putLong("consentedAt", System.currentTimeMillis()).apply()

    /** Also cover photos of men who are shirtless or in swimwear/underwear. */
    var blockMen: Boolean
        get() = sp.getBoolean("blockMen", false)
        set(v) = sp.edit().putBoolean("blockMen", v).apply()

    /** Covers show a heavy blur of the hidden photo (default) instead of a plain opaque block. */
    var blurCovers: Boolean
        get() = sp.getBoolean("blurCovers", true)
        set(v) = sp.edit().putBoolean("blurCovers", v).apply()

    /**
     * Short-video feeds: move on to the next video when the current one is covered.
     * Off by default in the play flavor to stay strictly aligned with the Play Accessibility
     * disclosure ("does not perform actions for you"); opt-in in settings.
     */
    var autoSkip: Boolean
        get() = sp.getBoolean("autoSkip", BuildConfig.DEBUG_TOOLS)
        set(v) = sp.edit().putBoolean("autoSkip", v).apply()

    /** Draw class names and scores on the rectangles (testing only). */
    var debugLabels: Boolean
        get() = BuildConfig.DEBUG_TOOLS && sp.getBoolean("debugLabels", true)
        set(v) = sp.edit().putBoolean("debugLabels", v).apply()

    /** React to finger-down (ACTION_OUTSIDE) before the first scroll event arrives. */
    var touchTrigger: Boolean
        get() = sp.getBoolean("touchTrigger", true)
        set(v) = sp.edit().putBoolean("touchTrigger", v).apply()
}
