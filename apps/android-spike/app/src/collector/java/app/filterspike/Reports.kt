package app.filterspike

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * The last scanned frame of an allowed app, kept in RAM only, at half size, for the report screen.
 * [regions] are in this half-size bitmap's coordinates.
 */
class ReportFrame(
    val bmp: Bitmap, val pkg: String, val at: Long, val regions: List<FrameRegion>,
    val level: Int, val blockMen: Boolean, val nudeGate: Float,
)

/** Shared between the service (worker thread) and the report screen (main thread). */
object ReportBuffer {
    @Volatile var last: ReportFrame? = null
    /** True while a report screen is open: no scans, no covers, the frame stays as it was. */
    @Volatile var paused = false

    /** Frames older than this are not offered: the user has moved on. */
    const val MAX_AGE_MS = 10 * 60_000L
    const val SCALE = 0.5f

    /**
     * Reports only from browsers, social, news and (since 11 Dec 2026, user's decision, spec 6.2.7) the WhatsApp
     * and Telegram chats: collector friends agree that whatever they report is collected, and only a report
     * they save leaves a crop. Mail, SMS, gallery, banks and every other app keep no frame at all.
     */
    private val ALLOWED_PKGS = listOf(
        // chats (images in a report only; the nudity gate still applies)
        "com.whatsapp", "com.whatsapp.w4b", "org.telegram.messenger", "org.telegram.plus", "org.thunderdog.challegram",
        // browsers
        "com.android.chrome", "com.chrome.", "org.mozilla.", "com.sec.android.app.sbrowser", "com.microsoft.emmx",
        "com.brave.browser", "com.opera.", "com.mi.globalbrowser", "com.android.browser", "com.duckduckgo.mobile",
        "com.google.android.googlequicksearchbox",
        // social and video
        "com.instagram.android", "com.instagram.barcelona", "com.facebook.katana", "com.facebook.lite",
        "com.zhiliaoapp.musically", "com.ss.android.ugc", "com.google.android.youtube", "com.twitter.android",
        "com.reddit.frontpage", "com.pinterest", "com.tumblr", "com.linkedin.android",
        // news
        "com.google.android.apps.magazines", "flipboard.app", "com.yahoo.mobile.client.android.yahoo",
    )
    /** Israeli news apps, by a word in the package name. */
    private val ALLOWED_WORDS = listOf("ynet", "walla", "mako", "haaretz", "maariv", "kikar", "srugim",
        "calcalist", "globes", "bhol", "israelhayom", "news")

    fun allowed(pkg: String): Boolean =
        ALLOWED_PKGS.any { pkg == it || pkg.startsWith(it) } || ALLOWED_WORDS.any { pkg.contains(it) }

    fun fresh(): ReportFrame? = last?.takeIf { System.currentTimeMillis() - it.at <= MAX_AGE_MS }
}

/** Reports saved on the phone (filesDir/reports): `<id>.json` and, when allowed, `<id>.jpg`. */
object ReportStore {
    /** Saved crops are at most this many pixels on the long side (ml/data stores images at max side 512). */
    private const val MAX_SIDE = 512

    private fun dir(c: Context) = File(c.filesDir, "reports").apply { mkdirs() }

    /** A random id per install: which phone a ZIP came from, without any name or account. */
    fun installId(c: Context): String {
        val sp = c.getSharedPreferences("collector", Context.MODE_PRIVATE)
        return sp.getString("installId", null) ?: UUID.randomUUID().toString().take(8).also {
            sp.edit().putString("installId", it).apply()
        }
    }

    fun count(c: Context): Int = dir(c).listFiles { f -> f.name.endsWith(".json") }?.size ?: 0

    /**
     * Saves one report. [box] is in [frame]'s (half-size) coordinates. The crop is written only when
     * [withImage]; otherwise the report keeps its metadata alone (suspected nudity, spec 6.2.7).
     */
    fun save(
        c: Context, frame: ReportFrame, kind: String, category: String, box: Rect, scores: Modesty.Scores?,
        covered: Boolean, drawnByUser: Boolean, withImage: Boolean, noImageReason: String?,
    ): String {
        val now = System.currentTimeMillis()
        val id = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date(now)) + "-" +
            UUID.randomUUID().toString().take(4)
        var saved = false
        if (withImage) {
            val r = Rect(box).apply { intersect(0, 0, frame.bmp.width, frame.bmp.height) }
            if (r.width() > 8 && r.height() > 8) {
                val crop = Bitmap.createBitmap(frame.bmp, r.left, r.top, r.width(), r.height())
                val s = MAX_SIDE.toFloat() / max(r.width(), r.height())
                val out = if (s < 1f) Bitmap.createScaledBitmap(crop, (r.width() * s).roundToInt(),
                    (r.height() * s).roundToInt(), true) else crop
                File(dir(c), "$id.jpg").outputStream().use { out.compress(Bitmap.CompressFormat.JPEG, 90, it) }
                if (out !== crop) out.recycle()
                crop.recycle()
                saved = true
            }
        }
        val inv = 1f / ReportBuffer.SCALE
        fun full(v: Int) = (v * inv).roundToInt()
        val json = JSONObject().apply {
            put("id", id)
            put("install", installId(c))
            put("kind", kind)                       // "fn" = should have been covered, "fp" = covered for nothing
            put("category", category)
            put("pkg", frame.pkg)
            put("frame_age_s", (now - frame.at) / 1000)
            put("level", frame.level)
            put("block_men", frame.blockMen)
            put("covered", covered)
            put("drawn_by_user", drawnByUser)
            put("box", JSONArray(listOf(full(box.left), full(box.top), full(box.right), full(box.bottom))))
            put("frame_size", JSONArray(listOf(full(frame.bmp.width), full(frame.bmp.height))))
            scores?.let { s ->
                put("scores", JSONObject().apply {
                    put("woman", s.woman.toDouble()); put("casual", s.casual.toDouble())
                    put("reveal", s.reveal.toDouble()); put("man", s.manPartial.toDouble())
                    put("nude", s.nude.toDouble()); put("strong", s.strong.toDouble())
                })
            }
            put("nude_gate", frame.nudeGate.toDouble())
            put("image", saved)
            noImageReason?.let { put("no_image_reason", it) }
            put("app_version", BuildConfig.VERSION_NAME)
            put("created_at", now)
        }
        File(dir(c), "$id.json").writeText(json.toString())
        return id
    }

    /** Every saved report in one ZIP under cacheDir/export (shared through a FileProvider), or null if none. */
    fun exportZip(c: Context): File? {
        val files = dir(c).listFiles()?.filter { it.isFile }?.sortedBy { it.name } ?: return null
        if (files.none { it.name.endsWith(".json") }) return null
        val outDir = File(c.cacheDir, "export").apply { deleteRecursively(); mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd-HHmm", Locale.US).format(Date())
        val zip = File(outDir, "reports-${installId(c)}-$stamp.zip")
        ZipOutputStream(zip.outputStream().buffered()).use { z ->
            for (f in files) {
                z.putNextEntry(ZipEntry(f.name))
                f.inputStream().use { it.copyTo(z) }
                z.closeEntry()
            }
        }
        return zip
    }

    fun deleteAll(c: Context) {
        dir(c).deleteRecursively()
        File(c.cacheDir, "export").deleteRecursively()
    }
}
