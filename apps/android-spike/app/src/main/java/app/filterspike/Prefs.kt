package app.filterspike

import android.content.Context

enum class VeilMode { OFF, SMART, ALWAYS }
enum class CaptureMode { AUTO, DISPLAY_ONLY }
enum class Level { BASIC, BALANCED }
enum class TilingMode { REGIONS, FULL_SCREEN }

/** Spike settings, shared by the activity and the service (same process). */
class Prefs(context: Context) {
    private val sp = context.getSharedPreferences("spike", Context.MODE_PRIVATE)

    var veilMode: VeilMode
        get() = VeilMode.valueOf(sp.getString("veil", VeilMode.SMART.name)!!)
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

    /** Draw class names and scores on the rectangles (testing only). */
    var debugLabels: Boolean
        get() = sp.getBoolean("debugLabels", true)
        set(v) = sp.edit().putBoolean("debugLabels", v).apply()

    /** React to finger-down (ACTION_OUTSIDE) before the first scroll event arrives. */
    var touchTrigger: Boolean
        get() = sp.getBoolean("touchTrigger", true)
        set(v) = sp.edit().putBoolean("touchTrigger", v).apply()
}
