package app.filterspike

import java.io.File

/**
 * Spike-only experiment knobs, read once per process from `<files dir>/exp.txt` ("prio=0 threads=2"): lets a phone test
 * change worker priority or XNNPACK threads without a rebuild (`tools/scroll_ab.sh`). Always the defaults in `play`
 * (BuildConfig.DEBUG_TOOLS is false there).
 */
object Exp {
    private val values: Map<String, String> by lazy {
        if (!BuildConfig.DEBUG_TOOLS) return@lazy emptyMap()
        runCatching {
            File("/storage/emulated/0/Android/data/app.filterspike/files/exp.txt").readText().trim().split(Regex("\\s+"))
                .mapNotNull { kv -> kv.split("=", limit = 2).takeIf { it.size == 2 }?.let { it[0] to it[1] } }.toMap()
        }.getOrDefault(emptyMap())
    }

    fun int(key: String, default: Int): Int = values[key]?.toIntOrNull() ?: default
}
