package app.filterspike

import android.Manifest
import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Rect
import android.os.Build
import android.util.Log
import android.view.Gravity
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.FileProvider
import com.google.android.material.button.MaterialButton
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.switchmaterial.SwitchMaterial
import kotlin.math.roundToInt

/**
 * Collector flavor (spec 6.2.7): keeps the last frame of an allowed app in RAM, offers "missed" / "covered for
 * nothing" reports from a quiet notification, and a home card to share the saved reports as a ZIP.
 */
object FlavorHooks {
    const val wantsFrames = true

    val scanPaused: Boolean get() = ReportBuffer.paused

    private const val CHANNEL = "reports"
    private const val NOTIFICATION_ID = 7
    private const val ASKED_NOTIFICATIONS = "askedNotifications"

    fun onServiceStarted(service: FilterService) {
        postNotification(service)
        ReportUploader.enqueue(service)
        RoutineCollector.enqueue(service)
        CoverLog.prune(service)
        ScanLog.prune(service)
    }

    fun onServiceStopped(service: FilterService) {
        service.getSystemService(NotificationManager::class.java)?.cancel(NOTIFICATION_ID)
        ReportBuffer.last = null
    }

    /** Worker thread, on every scan. A frame of an app outside the allowlist is never kept. */
    fun onFrame(service: FilterService, bmp: Bitmap, windowOffset: Rect, pkg: String, regions: List<FrameRegion>,
                level: Int, nudeGate: Float) {
        if (ReportBuffer.paused) return
        // After an install the service can run without any app event (currentPkg empty, CLAUDE.md "first enable"
        // bug; also on the emulator): then ask the active window (one IPC call, worker thread).
        val app = pkg.ifEmpty {
            runCatching { service.rootInActiveWindow?.packageName?.toString() }.getOrNull().orEmpty()
        }
        if (app == service.packageName || !ReportBuffer.allowed(app)) { ReportBuffer.last = null; return }
        val s = ReportBuffer.SCALE
        // A copy of its own: the caller recycles bmp, and scaling to the same size would hand bmp itself back.
        val kept = if (s == 1f) bmp.copy(Bitmap.Config.ARGB_8888, false) ?: return
            else Bitmap.createScaledBitmap(bmp, (bmp.width * s).roundToInt(), (bmp.height * s).roundToInt(), true)
        fun sc(r: Rect) = Rect((r.left * s).roundToInt(), (r.top * s).roundToInt(),
            (r.right * s).roundToInt(), (r.bottom * s).roundToInt())
        val scaledRegions = regions.map { it.copy(rect = sc(it.rect)) }
        ReportBuffer.last = ReportFrame(kept, app, System.currentTimeMillis(),
            scaledRegions, level, nudeGate)
        // Routine captures keep the full-resolution frame and boxes (user, 19 Dec 2026). Runs synchronously:
        // the caller recycles bmp right after onFrame returns.
        RoutineCollector.onFrame(service, bmp, app, regions, level, nudeGate)
    }

    // ---- cover log (CoverLog: on the phone only, never uploaded) --------------------------

    const val wantsCovers = true

    /** Worker thread: crops the places whose cover opens or closes, before the frame is recycled. */
    fun coverPixels(service: FilterService, bmp: Bitmap, windowOffset: Rect, scan: CoverScan): Any? =
        runCatching { CoverLog.pixels(service, bmp, windowOffset, scan) }.onFailure { Log.e("FilterSpike", "cover log", it) }.getOrNull()

    /** Main thread, after the scan's covers are on screen. */
    fun onCovers(service: FilterService, scan: CoverScan, pixels: Any?, shown: List<IntArray>, waiting: List<IntArray>) {
        runCatching { CoverLog.onCovers(service, scan, pixels as? CoverLog.Pixels, shown, waiting) }
            .onFailure { Log.e("FilterSpike", "cover log", it) }
        runCatching { ScanLog.onScan(service, scan, shown, waiting) }.onFailure { Log.e("FilterSpike", "scan log", it) }
    }

    /** Main thread: the screen moved while the scan ran, so its covers were never shown. */
    fun onScanDiscarded(service: FilterService, scan: CoverScan) {
        runCatching { ScanLog.onScan(service, scan, null, emptyList()) }.onFailure { Log.e("FilterSpike", "scan log", it) }
    }

    /** Main thread: the waiting covers are shown without a second answer. */
    fun onCoversReleased(why: String) {
        FilterService.instance?.let { CoverLog.onReleased(it); ScanLog.onReleased(it, why) }
    }
    fun onCoversCleared() { FilterService.instance?.let { CoverLog.onCleared(it) } }

    // ---- debug frame dump (`adb shell touch <files dir>/dump_next`, spike only) -----------

    const val wantsDump = true

    fun beginDump(service: Context, bmp: Bitmap): java.io.File? {
        val dumpFlag = java.io.File(service.getExternalFilesDir(null), "dump_next")
        if (!dumpFlag.exists()) return null
        val dumpDir = java.io.File(service.getExternalFilesDir(null), "dump").apply { deleteRecursively(); mkdirs() }
        dumpFlag.delete()
        runCatching {
            val half = Bitmap.createScaledBitmap(bmp, bmp.width / 2, bmp.height / 2, true)
            java.io.File(dumpDir, "screen.jpg").outputStream().use {
                half.compress(Bitmap.CompressFormat.JPEG, 85, it)
            }
            half.recycle()
        }
        return dumpDir
    }

    fun finishDump(
        dump: Any?, scanPkg: String, off: Rect, local: Rect, finder: String,
        cellMask: BooleanArray?, cellMapThr: Float?, screenRegions: List<Rect>,
        tiles: List<Rect>, modScores: List<Pair<Rect, Modesty.Scores>>, rects: List<CoverRect>,
    ) {
        val dumpDir = dump as? java.io.File ?: return
        runCatching {
            fun r(b: Rect) = "[${b.left},${b.top},${b.right},${b.bottom}]"
            java.io.File(dumpDir, "scan.json").writeText(buildString {
                append("{\"pkg\":\"$scanPkg\",\"offset\":[${off.left},${off.top}],")
                append("\"finder\":\"$finder\",\"content\":${r(Rect(local).apply { offset(off.left, off.top) })},")
                cellMask?.let { m -> append("\"cellmask\":\"${m.joinToString("") { if (it) "1" else "0" }}\",\"cellmap_thr\":$cellMapThr,") }
                append("\"regions\":[${screenRegions.joinToString(",") { r(it) }}],")
                append("\"tiles\":[${tiles.joinToString(",") { r(Rect(it).apply { offset(off.left, off.top) }) }}],")
                append("\"modesty\":[${modScores.joinToString(",") { (rr, sc) ->
                    "{\"region\":${r(Rect(rr).apply { offset(off.left, off.top) })},\"woman\":${sc.woman},\"casual\":${sc.casual},\"reveal\":${sc.reveal},\"man\":${sc.manPartial},\"nude\":${sc.nude},\"strong\":${sc.strong}}"
                }}],")
                append("\"covers\":[${rects.joinToString(",") { r(it.rect) }}]}")
            })
        }
    }

    // ---- notification -------------------------------------------------------------------

    private fun canNotify(c: Context) = Build.VERSION.SDK_INT < 33 ||
        c.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED

    fun postNotification(c: Context) {
        if (!canNotify(c)) return
        val nm = c.getSystemService(NotificationManager::class.java) ?: return
        nm.createNotificationChannel(NotificationChannel(CHANNEL, c.getString(R.string.report_channel),
            NotificationManager.IMPORTANCE_LOW).apply { setShowBadge(false) })
        fun action(kind: String, title: Int, code: Int) = Notification.Action.Builder(null, c.getString(title),
            PendingIntent.getActivity(c, code, Intent(c, ReportActivity::class.java)
                .putExtra(ReportActivity.EXTRA_KIND, kind)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)).build()
        val home = PendingIntent.getActivity(c, 0, Intent(c, HomeActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        val n = Notification.Builder(c, CHANNEL)
            .setSmallIcon(R.drawable.ic_eye_off)
            .setContentTitle(c.getString(R.string.report_notif_title))
            .setContentText(c.getString(R.string.report_notif_body))
            .setContentIntent(home)
            .setOngoing(true)
            .setShowWhen(false)
            .addAction(action(ReportActivity.KIND_FN, R.string.report_kind_fn, 1))
            .addAction(action(ReportActivity.KIND_FP, R.string.report_kind_fp, 2))
            .build()
        nm.notify(NOTIFICATION_ID, n)
    }

    // ---- home card ----------------------------------------------------------------------

    private var countView: TextView? = null
    private var routineStatusView: TextView? = null

    fun onHomeCreate(activity: Activity, column: ViewGroup) {
        val dp = activity.resources.displayMetrics.density
        val card = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundResource(R.drawable.bg_card_accent)
            val p = (20 * dp).roundToInt()
            setPadding(p, p, p, p)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT).apply { topMargin = (16 * dp).roundToInt() }
        }
        fun text(res: Int, style: Int) = TextView(activity).apply {
            setText(res); setTextAppearance(style); gravity = Gravity.START
        }
        card.addView(text(R.string.report_home_title, R.style.Text_Title))
        card.addView(text(R.string.report_home_how, R.style.Text_Item).apply {
            setTextColor(activity.getColor(R.color.ink_muted))
            setPadding(0, (6 * dp).roundToInt(), 0, 0)
        })
        countView = TextView(activity).apply {
            setTextAppearance(R.style.Text_Item)
            setPadding(0, (12 * dp).roundToInt(), 0, (4 * dp).roundToInt())
        }
        card.addView(countView)
        if (RoutineCollector.isConfigured) {
            val routineSwitch = SwitchMaterial(activity).apply {
                setText(R.string.routine_toggle_label)
                isChecked = RoutineCollector.isEnabled(activity)
                setOnCheckedChangeListener { _, checked ->
                    RoutineCollector.setEnabled(activity, checked)
                    refreshCount(activity)
                }
            }
            card.addView(routineSwitch)
            routineStatusView = TextView(activity).apply {
                setTextAppearance(R.style.Text_Item)
                setTextColor(activity.getColor(R.color.ink_muted))
                setPadding(0, 0, 0, (8 * dp).roundToInt())
            }
            card.addView(routineStatusView)
        }
        val row = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        val send = MaterialButton(activity).apply {
            setText(if (ReportUploader.isConfigured) R.string.report_retry_upload else R.string.report_send)
            setOnClickListener {
                if (ReportUploader.isConfigured) {
                    ReportUploader.enqueue(activity) { _, _ -> refreshCount(activity) }
                    RoutineCollector.enqueue(activity) { _, _ -> refreshCount(activity) }
                } else {
                    share(activity)
                }
            }
        }
        val delete = MaterialButton(activity, null, com.google.android.material.R.attr.borderlessButtonStyle).apply {
            setText(R.string.report_delete_all)
            setOnClickListener {
                MaterialAlertDialogBuilder(activity)
                    .setTitle(R.string.report_delete_all)
                    .setMessage(R.string.report_delete_confirm)
                    .setPositiveButton(R.string.report_delete_yes) { _, _ ->
                        ReportStore.deleteAll(activity)
                        RoutineCollector.deleteAll(activity)
                        CoverLog.deleteAll(activity)
                        ScanLog.deleteAll(activity)
                        refreshCount(activity)
                    }
                    .setNegativeButton(R.string.report_cancel, null)
                    .show()
            }
        }
        row.addView(send); row.addView(delete)
        card.addView(row)
        // Above the version / licenses footer, which is the column's last child.
        column.addView(card, (column.childCount - 1).coerceAtLeast(0))
    }

    fun onHomeResume(activity: Activity) {
        refreshCount(activity)
        ReportUploader.enqueue(activity) { _, _ -> refreshCount(activity) }
        RoutineCollector.enqueue(activity) { _, _ -> refreshCount(activity) }
        val prefs = Prefs(activity)
        if (BuildConfig.REQUIRE_CONSENT && !prefs.consented) return
        if (!canNotify(activity)) {
            val sp = activity.getSharedPreferences("collector", Context.MODE_PRIVATE)
            if (Build.VERSION.SDK_INT >= 33 && !sp.getBoolean(ASKED_NOTIFICATIONS, false)) {
                sp.edit().putBoolean(ASKED_NOTIFICATIONS, true).apply()
                activity.requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 7)
            }
        } else if (FilterService.instance != null) {
            postNotification(activity)
        }
    }

    private fun refreshCount(c: Context) {
        val queued = ReportStore.count(c)
        val uploaded = ReportUploader.uploadedCount(c)
        countView?.text = when {
            ReportUploader.isConfigured && queued == 0 && uploaded == 0 -> c.getString(R.string.report_count_none)
            ReportUploader.isConfigured && queued == 0 -> c.getString(R.string.report_count_uploaded_only, uploaded)
            ReportUploader.isConfigured -> c.getString(R.string.report_count_queued_and_uploaded, queued, uploaded)
            queued == 0 -> c.getString(R.string.report_count_none)
            else -> c.resources.getQuantityString(R.plurals.report_count, queued, queued)
        }
        val rQueued = RoutineCollector.queuedCount(c)
        val rUploaded = RoutineCollector.uploadedCount(c)
        routineStatusView?.text = if (RoutineCollector.isEnabled(c)) {
            c.getString(R.string.routine_status_on, rQueued, rUploaded)
        } else {
            c.getString(R.string.routine_status_off, rUploaded)
        }
    }

    private fun share(activity: Activity) {
        val zip = ReportStore.exportZip(activity)
        if (zip == null) {
            MaterialAlertDialogBuilder(activity).setMessage(R.string.report_count_none)
                .setPositiveButton(R.string.ok, null).show()
            return
        }
        val uri = FileProvider.getUriForFile(activity, activity.packageName + ".reports", zip)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "application/zip"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, zip.name)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        activity.startActivity(Intent.createChooser(send, activity.getString(R.string.report_send)))
    }
}
