package app.filterspike

import android.content.ClipData
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Rect
import android.net.Uri
import android.os.Build
import android.widget.Toast
import androidx.core.content.FileProvider
import java.io.File
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * User-initiated false-cover report by email (from the mail button shown next to "cover again"
 * on an already-revealed photo). Nothing is stored in the background: a single frame is captured
 * only when the user taps the button, cropped strictly to the revealed photo, saved to one
 * overwritten temporary cache file, and handed to the phone's mail app for the user to review and
 * send themselves.
 */
object ReportMail {
    private const val DIR_NAME = "report_mail"
    private const val FILE_NAME = "photo.jpg"
    const val MAX_SIDE_PX = 1080
    private const val MIN_CROP_PX = 8
    private const val JPEG_QUALITY = 88

    /** Removes any previous temporary report image from cache. */
    fun clearCache(context: Context) {
        runCatching { File(context.cacheDir, DIR_NAME).deleteRecursively() }
    }

    /**
     * Crops [fullBitmap] to [screenRect] (shifted by [winBounds] into bitmap coordinates),
     * scales it down if larger than [MAX_SIDE_PX], and writes it to the single temporary cache file.
     * Caller owns and recycles [fullBitmap].
     */
    fun savePhoto(context: Context, fullBitmap: Bitmap, screenRect: Rect, winBounds: Rect): File? {
        val box = cropBounds(
            screenRect.left, screenRect.top, screenRect.right, screenRect.bottom,
            winBounds.left, winBounds.top, fullBitmap.width, fullBitmap.height,
        ) ?: return null
        val cropW = box[2] - box[0]
        val cropH = box[3] - box[1]
        val cropped = Bitmap.createBitmap(fullBitmap, box[0], box[1], cropW, cropH)
        val (outW, outH) = scaledSize(cropW, cropH, MAX_SIDE_PX)
        val outBmp = if (outW != cropW || outH != cropH) {
            Bitmap.createScaledBitmap(cropped, outW, outH, true).also { cropped.recycle() }
        } else cropped
        return try {
            val dir = File(context.cacheDir, DIR_NAME).apply { mkdirs() }
            val file = File(dir, FILE_NAME)
            file.outputStream().use { out ->
                if (!outBmp.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out)) return null
            }
            file
        } finally {
            outBmp.recycle()
        }
    }

    /**
     * Opens the user's mail app with a draft to [R.string.contact_email] and [file] attached.
     * Returns true if an activity was launched.
     */
    fun openMail(context: Context, file: File, prefs: Prefs, why: String): Boolean {
        val address = context.getString(R.string.contact_email)
        if (address.isEmpty()) return false
        val sensitivity = context.getString(
            when (prefs.sensitivity) {
                Sensitivity.RELAXED -> R.string.home_sensitivity_relaxed
                Sensitivity.BALANCED -> R.string.home_sensitivity_balanced
                Sensitivity.STRICT -> R.string.home_sensitivity_strict
            }
        )
        val subject = context.getString(R.string.report_mail_subject, context.getString(R.string.app_name))
        val whyLine = if (why.isNotBlank()) context.getString(R.string.report_mail_why_line, why) else ""
        val body = context.getString(
            R.string.report_mail_body,
            BuildConfig.VERSION_NAME,
            prefs.modestyLevel,
            sensitivity,
            whyLine,
            "${Build.MANUFACTURER} ${Build.MODEL}",
            Build.VERSION.RELEASE,
        )
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.reports", file)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "image/jpeg"
            putExtra(Intent.EXTRA_EMAIL, arrayOf(address))
            putExtra(Intent.EXTRA_SUBJECT, subject)
            putExtra(Intent.EXTRA_TEXT, body)
            putExtra(Intent.EXTRA_STREAM, uri)
            clipData = ClipData.newRawUri("photo", uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        // Prefer mail apps directly via selector; fall back to a chooser if the device has no mailto handler for selector.
        val mailOnly = Intent(send).apply {
            selector = Intent(Intent.ACTION_SENDTO, Uri.parse("mailto:"))
        }
        if (runCatching { context.startActivity(mailOnly) }.isSuccess) return true
        val chooser = Intent.createChooser(send, context.getString(R.string.report_mail_chooser)).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        if (runCatching { context.startActivity(chooser) }.isSuccess) return true
        Toast.makeText(context, context.getString(R.string.contact_no_mail_app, address), Toast.LENGTH_LONG).show()
        return false
    }

    /** Pure: clamps [screenLeft..screenBottom] into [0..bmpWidth] x [0..bmpHeight] after subtracting window origin. */
    internal fun cropBounds(
        screenLeft: Int, screenTop: Int, screenRight: Int, screenBottom: Int,
        winLeft: Int, winTop: Int, bmpWidth: Int, bmpHeight: Int,
    ): IntArray? {
        if (bmpWidth <= 0 || bmpHeight <= 0) return null
        val l = (screenLeft - winLeft).coerceIn(0, bmpWidth)
        val t = (screenTop - winTop).coerceIn(0, bmpHeight)
        val r = (screenRight - winLeft).coerceIn(0, bmpWidth)
        val b = (screenBottom - winTop).coerceIn(0, bmpHeight)
        if (r - l < MIN_CROP_PX || b - t < MIN_CROP_PX) return null
        return intArrayOf(l, t, r, b)
    }

    /** Pure: downscales [w]x[h] so the longer side is at most [maxSide]; never upscales. */
    internal fun scaledSize(w: Int, h: Int, maxSide: Int = MAX_SIDE_PX): Pair<Int, Int> {
        val longSide = max(w, h)
        if (longSide <= maxSide || maxSide <= 0) return w to h
        val scale = maxSide.toFloat() / longSide
        return max(1, (w * scale).roundToInt()) to max(1, (h * scale).roundToInt())
    }

    /** Pure: the report-by-mail button appears only after a cover is revealed, never on sure nudity. */
    internal fun shouldShowReportButton(
        revealed: Boolean, sure: Boolean, hasEmail: Boolean, coverWidthPx: Int, buttonPx: Int,
    ): Boolean = revealed && !sure && hasEmail && coverWidthPx >= 2 * buttonPx
}
