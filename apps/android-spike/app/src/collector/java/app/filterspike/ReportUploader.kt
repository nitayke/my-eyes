package app.filterspike

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Base64
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

/**
 * Background uploader for explicitly saved collector reports (spec 6.2.7, user 17 Dec 2026).
 * Exists ONLY in `src/collector`; never compiled into `play` or `spike`.
 *
 * Reads queued `<id>.json` (+ optional `<id>.jpg`) from `filesDir/reports`, wraps them into
 * `{"meta": {...}, "image_b64": "..."}`, and POSTs to `BuildConfig.COLLECTOR_URL` with
 * `X-Collector-Token`. Deletes local files after a 2xx response and tracks how many reports
 * have been uploaded. When `COLLECTOR_URL` or `COLLECTOR_TOKEN` is blank, this is a no-op
 * and the user can still export a ZIP manually.
 */
object ReportUploader {
    private const val TAG = "FilterSpike"
    private const val PREF_UPLOADED = "uploadedCount"
    private const val TIMEOUT_MS = 15_000

    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "collector-upload").apply { isDaemon = true }
    }
    private val mainHandler = Handler(Looper.getMainLooper())

    val isConfigured: Boolean
        get() = BuildConfig.COLLECTOR_URL.isNotBlank() && BuildConfig.COLLECTOR_TOKEN.isNotBlank()

    fun uploadedCount(c: Context): Int =
        c.getSharedPreferences("collector", Context.MODE_PRIVATE).getInt(PREF_UPLOADED, 0)

    private fun incUploaded(c: Context) {
        val sp = c.getSharedPreferences("collector", Context.MODE_PRIVATE)
        sp.edit().putInt(PREF_UPLOADED, sp.getInt(PREF_UPLOADED, 0) + 1).apply()
    }

    /** Enqueues a drain of all queued local reports. Optional [onDone] runs on the main thread. */
    fun enqueue(c: Context, onDone: ((uploaded: Int, remaining: Int) -> Unit)? = null) {
        if (!isConfigured) {
            onDone?.let { cb -> mainHandler.post { cb(0, ReportStore.count(c)) } }
            return
        }
        val app = c.applicationContext
        executor.execute {
            var sent = 0
            val files = ReportStore.queuedJsonFiles(app)
            for (jsonFile in files) {
                val id = jsonFile.name.removeSuffix(".json")
                val jpgFile = File(jsonFile.parentFile, "$id.jpg")
                val code = uploadOne(jsonFile, jpgFile)
                when {
                    code in 200..299 -> {
                        jsonFile.delete()
                        if (jpgFile.exists()) jpgFile.delete()
                        incUploaded(app)
                        sent++
                    }
                    code == 422 -> {
                        // Schema rejection: skip so one bad file doesn't block the queue.
                        Log.w(TAG, "collector upload rejected (422) for $id")
                    }
                    else -> {
                        // Offline, 401, 5xx: stop batch and retry next time.
                        Log.w(TAG, "collector upload paused (status=$code); will retry later")
                        break
                    }
                }
            }
            val remaining = ReportStore.count(app)
            onDone?.let { cb -> mainHandler.post { cb(sent, remaining) } }
        }
    }

    private fun uploadOne(jsonFile: File, jpgFile: File): Int {
        val payload = try {
            val meta = JSONObject(jsonFile.readText(Charsets.UTF_8))
            val body = JSONObject().apply {
                put("meta", meta)
                if (meta.optBoolean("image", false) && jpgFile.isFile) {
                    put("image_b64", Base64.encodeToString(jpgFile.readBytes(), Base64.NO_WRAP))
                }
            }
            body.toString().toByteArray(Charsets.UTF_8)
        } catch (e: Exception) {
            Log.w(TAG, "collector payload build failed: ${e.javaClass.simpleName}")
            return 422
        }

        var conn: HttpURLConnection? = null
        return try {
            conn = (URL(BuildConfig.COLLECTOR_URL).openConnection() as HttpURLConnection).apply {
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
            Log.w(TAG, "collector network error: ${e.javaClass.simpleName}")
            -1
        } finally {
            conn?.disconnect()
        }
    }
}
