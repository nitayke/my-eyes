package app.filterspike

import android.content.Context
import android.util.Log
import java.io.File

/**
 * One scan, from trigger to overlay update. All times are SystemClock.uptimeMillis().
 *
 * - latencyMs: last motion (scroll/touch/window change) -> rectangles on screen.
 * - convertMs: photo-region search and tiling (and nothing else).
 * - peekMs: how long content that needed covering was visible uncovered. 0 when the veil
 *   stayed up through the capture (window capture); only meaningful when rects > 0.
 */
data class ScanRecord(
    val trigger: String,
    val pkg: String,
    val captureKind: String,     // "window" | "display"
    val veilAtCapture: Boolean,
    val captureMs: Long,
    val convertMs: Long,
    val inferMs: Long,
    val latencyMs: Long,
    val peekMs: Long?,
    val rects: Int,
    val mediaDense: Boolean,
    val regions: Int = 0,
    val tiles: Int = 0,
    /** Regions that no cache or page memory knew (classified now, or covered unclassified past the cap). */
    val newRegions: Int = 0,
)

object Metrics {
    private const val TAG = "FilterSpike"
    private const val MAX = 500
    private val records = ArrayDeque<ScanRecord>()
    private var file: File? = null

    @Volatile var throttled = 0
    @Volatile var discarded = 0
    /** Touches that scheduled no scan because the keyboard was up. */
    @Volatile var touchSkipped = 0
    /** Captures identical to the last applied scan (no scan work done). */
    @Volatile var unchanged = 0
    /** Content scans where only pixels inside the last regions changed (regions reused, slower content scans). */
    @Volatile var regionOnly = 0
    /** Scans that held a borderline cover back for a second look ([CoverHold]). */
    @Volatile var heldScans = 0
    /** Looks the service took by itself ([VideoWatch]), and those of them that ended without the model. */
    @Volatile var watchLooks = 0
    @Volatile var watchSkipped = 0
    /** Display captures taken with our covers off the screen ([OwnCovers]). */
    @Volatile var peeks = 0
    @Volatile var lastError: String? = null

    fun init(context: Context) {
        // The CSV (package names + timings) is a spike measurement tool; Play builds keep
        // metrics in memory only.
        if (!BuildConfig.DEBUG_TOOLS) return
        file = File(context.getExternalFilesDir(null) ?: context.filesDir, "metrics.csv").also {
            if (!it.exists()) it.writeText(
                "trigger,pkg,capture,veil,captureMs,convertMs,inferMs,latencyMs,peekMs,rects,mediaDense,regions,tiles,newRegions\n"
            )
        }
    }

    val filePath: String? get() = file?.absolutePath

    @Synchronized
    fun add(r: ScanRecord) {
        records.addLast(r)
        if (records.size > MAX) records.removeFirst()
        if (BuildConfig.DEBUG_TOOLS) Log.i(TAG, r.toString())   // the app's name is in it
        runCatching {
            file?.appendText(
                listOf(r.trigger, r.pkg, r.captureKind, r.veilAtCapture, r.captureMs, r.convertMs,
                    r.inferMs, r.latencyMs, r.peekMs ?: "", r.rects, r.mediaDense, r.regions, r.tiles, r.newRegions)
                    .joinToString(",") + "\n"
            )
        }
    }

    @Synchronized
    fun reset() {
        records.clear(); throttled = 0; discarded = 0; touchSkipped = 0; unchanged = 0; regionOnly = 0; lastError = null
    }

    @Synchronized
    fun summary(): String {
        if (records.isEmpty()) return "אין עדיין סריקות. הפעל את השירות וגלול באינסטגרם או בדפדפן."
        fun pct(xs: List<Long>, p: Double): Long =
            if (xs.isEmpty()) -1 else xs.sorted()[((xs.size - 1) * p).toInt()]
        fun line(name: String, xs: List<Long>) =
            if (xs.isEmpty()) "$name: —" else "$name: חציון ${pct(xs, 0.5)}ms · p90 ${pct(xs, 0.9)}ms (n=${xs.size})"

        val sb = StringBuilder()
        for ((kind, rs) in records.groupBy { it.captureKind }) {
            sb.appendLine("— צילום $kind —")
            sb.appendLine(line("זמן עד מלבן", rs.filter { it.rects > 0 }.map { it.latencyMs }))
            sb.appendLine(line("הצצה (כשהיה מה לכסות)", rs.filter { it.rects > 0 }.mapNotNull { it.peekMs }))
            sb.appendLine(line("צילום", rs.map { it.captureMs }))
            sb.appendLine(line("איתור תמונות + חלוקה", rs.map { it.convertMs }))
            sb.appendLine(line("הסקה", rs.map { it.inferMs }))
            sb.appendLine("אריחים לסריקה: ממוצע ${"%.1f".format(rs.map { it.tiles }.average())} · " +
                "סריקות בלי אף אריח: ${rs.count { it.tiles == 0 }}")
        }
        val total = records.sumOf { it.captureMs + it.convertMs + it.inferMs }
        sb.appendLine("סריקות: ${records.size} · זמן עיבוד מצטבר: ${total / 1000.0}s")
        sb.appendLine("נדחו בגלל הגבלת קצב: $throttled · נזרקו (תנועה באמצע): $discarded")
        lastError?.let { sb.appendLine("שגיאה אחרונה: $it") }
        return sb.toString()
    }
}
