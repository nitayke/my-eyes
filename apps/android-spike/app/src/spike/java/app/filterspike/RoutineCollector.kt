package app.filterspike

import android.content.Context
import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import android.util.Base64
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import java.util.concurrent.Executors
import kotlin.math.roundToInt

/**
 * Optional routine full-screen capture & background upload (developer `spike` flavor only,
 * user 17 Dec 2026). Disabled by default; toggled from the Home card.
 *
 * When enabled, captures at most one half-size screen every [INTERVAL_MS] (3 minutes) across
 * every scanned app (banks/payments/HMO/gov are already excluded by [ReportBuffer.allowed]),
 * skips unchanged screens and skips any screen where a scored region trips `nudeGate`.
 * Uploads to `BuildConfig.ROUTINE_URL` (private `routine-screens` bucket) with `X-Collector-Token`.
 */
object RoutineCollector {
    private const val TAG = "FilterSpike"
    private const val PREF_ENABLED = "routineEnabled"
    private const val PREF_UPLOADED = "routineUploadedCount"
    private const val INTERVAL_MS = 3 * 60_000L
    private const val TIMEOUT_MS = 15_000
    private const val JPEG_QUALITY = 80

    @Volatile private var lastCaptureAt = 0L
    @Volatile private var lastSignature = 0L

    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "routine-upload").apply { isDaemon = true }
    }
    private val mainHandler = Handler(Looper.getMainLooper())

    private fun dir(c: Context) = File(c.filesDir, "routine").apply { mkdirs() }

    val isConfigured: Boolean
        get() = BuildConfig.ROUTINE_URL.isNotBlank() && BuildConfig.COLLECTOR_TOKEN.isNotBlank()

    fun isEnabled(c: Context): Boolean =
        c.getSharedPreferences("collector", Context.MODE_PRIVATE).getBoolean(PREF_ENABLED, false)

    fun setEnabled(c: Context, enabled: Boolean) {
        c.getSharedPreferences("collector", Context.MODE_PRIVATE).edit().putBoolean(PREF_ENABLED, enabled).apply()
    }

    fun queuedCount(c: Context): Int =
        dir(c).listFiles { f -> f.isFile && f.name.endsWith(".json") }?.size ?: 0

    fun uploadedCount(c: Context): Int =
        c.getSharedPreferences("collector", Context.MODE_PRIVATE).getInt(PREF_UPLOADED, 0)

    private fun incUploaded(c: Context) {
        val sp = c.getSharedPreferences("collector", Context.MODE_PRIVATE)
        sp.edit().putInt(PREF_UPLOADED, sp.getInt(PREF_UPLOADED, 0) + 1).apply()
    }

    fun deleteAll(c: Context) {
        dir(c).deleteRecursively()
    }

    /** Called on the service worker thread from [FlavorHooks.onFrame]. */
    fun onFrame(
        c: Context,
        half: Bitmap,
        pkg: String,
        regions: List<FrameRegion>,
        level: Int,
        blockMen: Boolean,
        nudeGate: Float,
    ) {
        if (!isConfigured || !isEnabled(c)) return
        val now = System.currentTimeMillis()
        if (now - lastCaptureAt < INTERVAL_MS) return

        // Safety gate: never capture a routine screenshot if any region is suspected nude.
        if (regions.any { it.scores != null && it.scores.nude >= nudeGate }) return

        val sig = screenSignature(half, pkg, regions.size)
        if (sig == lastSignature) return

        lastCaptureAt = now
        lastSignature = sig

        val id = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date(now)) + "-" +
            UUID.randomUUID().toString().take(4)
        val outDir = dir(c)
        val jpgFile = File(outDir, "$id.jpg")
        try {
            jpgFile.outputStream().use { half.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, it) }
        } catch (e: Exception) {
            Log.w(TAG, "routine jpeg write failed: ${e.javaClass.simpleName}")
            jpgFile.delete()
            return
        }

        val inv = 1f / ReportBuffer.SCALE
        fun full(v: Int) = (v * inv).roundToInt()

        val regArr = JSONArray()
        for (r in regions.take(40)) {
            val obj = JSONObject().apply {
                put("box", JSONArray(listOf(full(r.rect.left), full(r.rect.top), full(r.rect.right), full(r.rect.bottom))))
                put("covered", r.covered)
                r.scores?.let { s ->
                    put("scores", JSONObject().apply {
                        put("woman", s.woman.toDouble())
                        put("casual", s.casual.toDouble())
                        put("reveal", s.reveal.toDouble())
                        put("man", s.manPartial.toDouble())
                        put("nude", s.nude.toDouble())
                        put("strong", s.strong.toDouble())
                    })
                }
            }
            regArr.put(obj)
        }

        val meta = JSONObject().apply {
            put("id", id)
            put("install", ReportStore.installId(c))
            put("kind", "routine")
            put("pkg", pkg)
            put("level", level)
            put("block_men", blockMen)
            put("frame_size", JSONArray(listOf(full(half.width), full(half.height))))
            put("nude_gate", nudeGate.toDouble())
            put("regions", regArr)
            put("app_version", BuildConfig.VERSION_NAME)
            put("created_at", now)
        }
        File(outDir, "$id.json").writeText(meta.toString())
        enqueue(c)
    }

    private fun screenSignature(bmp: Bitmap, pkg: String, regionCount: Int): Long {
        var h = pkg.hashCode().toLong() * 31L + regionCount
        val w = bmp.width
        val hh = bmp.height
        if (w >= 4 && hh >= 4) {
            for (yi in 1..3) {
                for (xi in 1..3) {
                    h = h * 31L + bmp.getPixel((w * xi) / 4, (hh * yi) / 4)
                }
            }
        }
        return h
    }

    fun enqueue(c: Context, onDone: ((uploaded: Int, remaining: Int) -> Unit)? = null) {
        if (!isConfigured) {
            onDone?.let { cb -> mainHandler.post { cb(0, queuedCount(c)) } }
            return
        }
        val app = c.applicationContext
        executor.execute {
            var sent = 0
            val files = dir(app).listFiles { f -> f.isFile && f.name.endsWith(".json") }
                ?.sortedBy { it.name } ?: emptyList()
            for (jsonFile in files) {
                val id = jsonFile.name.removeSuffix(".json")
                val jpgFile = File(jsonFile.parentFile, "$id.jpg")
                if (!jpgFile.isFile) {
                    jsonFile.delete()
                    continue
                }
                val code = uploadOne(jsonFile, jpgFile)
                when {
                    code in 200..299 -> {
                        jsonFile.delete()
                        jpgFile.delete()
                        incUploaded(app)
                        sent++
                    }
                    code == 422 -> {
                        Log.w(TAG, "routine upload rejected (422) for $id; dropping")
                        jsonFile.delete()
                        jpgFile.delete()
                    }
                    else -> {
                        Log.w(TAG, "routine upload paused (status=$code); will retry later")
                        break
                    }
                }
            }
            val remaining = queuedCount(app)
            onDone?.let { cb -> mainHandler.post { cb(sent, remaining) } }
        }
    }

    private fun uploadOne(jsonFile: File, jpgFile: File): Int {
        val payload = try {
            val meta = JSONObject(jsonFile.readText(Charsets.UTF_8))
            val body = JSONObject().apply {
                put("meta", meta)
                put("image_b64", Base64.encodeToString(jpgFile.readBytes(), Base64.NO_WRAP))
            }
            body.toString().toByteArray(Charsets.UTF_8)
        } catch (e: Exception) {
            Log.w(TAG, "routine payload build failed: ${e.javaClass.simpleName}")
            return 422
        }

        var conn: HttpURLConnection? = null
        return try {
            conn = (URL(BuildConfig.ROUTINE_URL).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = TIMEOUT_MS
                readTimeout = TIMEOUT_MS
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setRequestProperty("X-Collector-Token", BuildConfig.COLLECTOR_TOKEN)
                setFixedLengthStreamingMode(payload.size)
            }
            conn.outputStream.use { it.write(payload) }
            conn.responseCode
        } catch (e: Exception) {
            Log.w(TAG, "routine network error: ${e.javaClass.simpleName}")
            -1
        } finally {
            conn?.disconnect()
        }
    }
}
