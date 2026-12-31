package app.filterspike

import android.content.Context
import android.graphics.Rect
import android.os.Build
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.roundToInt

/**
 * Developer build only (user, 29 Dec 2026): every scan's decision about every region, covered or not, so that "why was this not
 * covered" can be answered later. JSON lines in `filesDir/scanlog/<time>.jsonl`: a `setup` line (app, model, thresholds) at the start of
 * each file and whenever level or sensitivity changes, a `scan` line per scan, a `released` line when waiting covers are shown unasked.
 *
 * Numbers and decisions only: no pictures, no screen text, no window titles; the app's package name is in it, as in [CoverLog].
 * **Never uploaded**: no network code here, and the uploaders do not read this folder. Apps outside the report allowlist are not logged.
 * Deleted after [MAX_AGE_MS], past [MAX_BYTES], and with "delete all" on the home card. All JSON and disk work is on a background
 * thread; when that falls behind, lines are dropped and counted, never waited for. `exp.txt` `scanlog=0` turns it off.
 */
object ScanLog {
    private const val TAG = "FilterSpike"
    private const val MAX_AGE_MS = 3 * 24 * 3600_000L
    private const val MAX_BYTES = 30L * 1024 * 1024
    private const val FILE_BYTES = 1024 * 1024L
    private const val MAX_QUEUED = 100

    private val enabled by lazy { Exp.int("scanlog", 1) == 1 }
    private val writer = Executors.newSingleThreadExecutor { r ->
        Thread({
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
            r.run()
        }, "scan-log").apply { isDaemon = true }
    }
    private val queued = AtomicInteger()
    private val dropped = AtomicInteger()

    // Writer thread only.
    private var file: File? = null
    private var setup = ""
    private var model: JSONObject? = null

    private fun dir(c: Context) = File(c.filesDir, "scanlog")

    /** Main thread. [shown], [waiting]: covers in screen coordinates at the scan's anchor; [shown] null = the scan was thrown away. */
    fun onScan(c: Context, s: CoverScan, shown: List<IntArray>?, waiting: List<IntArray>) {
        if (!enabled || ReportBuffer.paused || s.pkg == c.packageName || !ReportBuffer.allowed(s.pkg)) return
        val at = System.currentTimeMillis()
        submit(c) {
            if (setup != "${s.level} ${s.sensitivity}" || file == null) {
                append(c, setupLine(c, s, at))
                setup = "${s.level} ${s.sensitivity}"
            }
            append(c, scanLine(s, shown, waiting, at))
        }
    }

    /** Main thread: covers that waited for a second look are shown without its answer. */
    fun onReleased(c: Context, why: String) {
        if (!enabled) return
        val at = System.currentTimeMillis()
        submit(c) { if (file != null) append(c, JSONObject().put("t", "released").put("at", at).put("why", why)) }
    }

    private fun submit(c: Context, work: () -> Unit) {
        if (queued.get() >= MAX_QUEUED) { dropped.incrementAndGet(); return }
        queued.incrementAndGet()
        writer.execute {
            try { work() } catch (e: Exception) { Log.w(TAG, "scan log", e) } finally { queued.decrementAndGet() }
            if ((file?.length() ?: 0L) > FILE_BYTES) { file = null; pruneNow(c) }
        }
    }

    private fun append(c: Context, j: JSONObject) {
        val f = file ?: File(dir(c).apply { mkdirs() }, "${System.currentTimeMillis()}.jsonl").also { file = it }
        f.appendText(j.toString() + "\n")
    }

    private fun setupLine(c: Context, s: CoverScan, at: Long) = JSONObject().apply {
        put("t", "setup"); put("at", at)
        put("app_version", BuildConfig.VERSION_NAME); put("version_code", BuildConfig.VERSION_CODE)
        put("sdk", Build.VERSION.SDK_INT); put("density", c.resources.displayMetrics.densityDpi)
        put("model", model ?: modelInfo(c).also { model = it })
        put("level", s.level); put("sensitivity", s.sensitivity)
        put("thresholds", CoverLog.thresholds(s.thresholds).apply {
            put("strong_woman_min", ModestyThresholds.STRONG_WOMAN_MIN.toDouble())
            put("look_inset", s.thresholds.lookInset.toDouble()); put("look_margin", s.thresholds.lookMargin.toDouble())
        })
    }

    /** The sidecar's name for the model, and the size and hash of the model file: a sidecar can travel with the wrong weights. */
    private fun modelInfo(c: Context) = JSONObject().apply {
        runCatching { put("name", JSONObject(c.assets.open(ModestyThresholds.SIDECAR).bufferedReader().use { it.readText() }).optString("model")) }
        runCatching {
            val sha = MessageDigest.getInstance("SHA-256")
            var size = 0L
            c.assets.open(Modesty.MODEL_ASSET).use { i ->
                val buf = ByteArray(64 * 1024)
                while (true) { val n = i.read(buf); if (n < 0) break; sha.update(buf, 0, n); size += n }
            }
            put("bytes", size); put("sha256", sha.digest().joinToString("") { "%02x".format(it) })
        }
    }

    private fun scanLine(s: CoverScan, shown: List<IntArray>?, waiting: List<IntArray>, at: Long) = JSONObject().apply {
        put("t", "scan"); put("at", at); put("pkg", s.pkg)
        put("reason", s.reason); put("trigger", s.trigger); put("anchor_y", s.anchorY.roundToInt())
        put("motion_to_frame_ms", s.motionToFrameMs); put("capture_ms", s.captureMs); put("find_ms", s.findMs); put("infer_ms", s.inferMs)
        if (s.secondLook) put("second_look", true)
        if (shown == null) put("discarded", true)
        put("shown", shown?.size ?: 0); put("waiting", waiting.size)
        put("regions", JSONArray().apply {
            s.scores.forEachIndexed { i, (r, v) ->
                val n = s.notes[i]
                val why = ScanVerdict.of(s.thresholds, s.level, v, n.small, n.strip)
                put(JSONObject().apply {
                    put("box", box(r)); put("scores", scores(v)); put("why", why); put("source", n.source)
                    if (n.small) put("small", true)
                    if (n.strip) put("strip", true)
                    n.views?.let { (a, b) -> put("views", JSONArray().put(scores(a)).put(scores(b))) }
                    if (!why.startsWith("no:")) {
                        val q = intArrayOf(r.left, r.top, r.right, r.bottom)
                        put("clear", s.thresholds.isClear(s.level, v, n.small))
                        put("fate", ScanVerdict.fate(shown != null, waiting.any { it.contentEquals(q) }, shown.orEmpty().any { CoverHold.samePhoto(it, q) }))
                    }
                })
            }
        })
        if (s.unclassified.isNotEmpty()) put("unclassified", JSONArray(s.unclassified.map { box(it) }))
        if (s.skippedSmall > 0) put("skipped_small", s.skippedSmall)
        dropped.getAndSet(0).takeIf { it > 0 }?.let { put("lines_dropped_before", it) }
    }

    private fun box(r: Rect) = JSONArray(listOf(r.left, r.top, r.right, r.bottom))

    /** woman, casual, reveal, man, nude, strong; four digits are enough next to thresholds of .02. */
    private fun scores(v: Modesty.Scores) = JSONObject().apply {
        fun p(k: String, x: Float) = put(k, (x * 10_000).roundToInt() / 10_000.0)
        p("woman", v.woman); p("casual", v.casual); p("reveal", v.reveal); p("man", v.manPartial); p("nude", v.nude); p("strong", v.strong); p("child", v.child)
        if (v.face >= 0f) p("face", v.face)
    }

    fun prune(c: Context) = writer.execute { pruneNow(c) }

    /** Newest files first: too old or past the size limit go. */
    private fun pruneNow(c: Context) {
        runCatching {
            val cutoff = System.currentTimeMillis() - MAX_AGE_MS
            var bytes = 0L
            for (f in dir(c).listFiles().orEmpty().sortedByDescending { it.name }) {
                bytes += f.length()
                if (f != file && (bytes > MAX_BYTES || f.lastModified() < cutoff)) f.delete()
            }
        }.onFailure { Log.w(TAG, "scan log prune", it) }
    }

    fun deleteAll(c: Context) = writer.execute { file = null; dir(c).deleteRecursively() }
}
