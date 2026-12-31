package app.filterspike

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.os.SystemClock
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Developer build only (user, 24 Dec 2026): what was covered, why, for how long, and what the model saw. One record per cover in
 * `filesDir/coverlog`: `<id>.json`, `<id>_a.jpg` (the covered area in the frame that raised the cover) and `<id>_b.jpg` (the same place
 * in the frame that dropped it). A cover that flashed is marked `flash` ([CoverTracker.Item.flash]).
 *
 * **Never uploaded**: there is no network code here and the uploaders do not read this folder. The covered area only, never the whole
 * screen. Deleted after [MAX_AGE_MS], past [MAX_RECORDS] records or [MAX_BYTES], and with "delete all" on the home card.
 * Pulled to the PC by hand: `ml/cover_log_pull.py`. `exp.txt` `coverlog=0` turns it off.
 */
object CoverLog {
    private const val TAG = "FilterSpike"
    private const val MAX_SIDE = 960
    private const val MAX_AGE_MS = 3 * 24 * 3600_000L
    private const val MAX_RECORDS = 500
    private const val MAX_BYTES = 150L * 1024 * 1024
    private const val PRUNE_EVERY = 10

    private val enabled by lazy { Exp.int("coverlog", 1) == 1 }
    private val writer = Executors.newSingleThreadExecutor { r ->
        Thread({
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
            r.run()
        }, "cover-log").apply { isDaemon = true }
    }
    private val tracker = CoverTracker {
        SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date()) + "-" + UUID.randomUUID().toString().take(6)
    }
    /** The parts of a record that do not change, by item id. Main thread. */
    private val records = HashMap<String, JSONObject>()
    private var opened = 0

    /** An open cover, for the worker thread: it must know which places to crop before the frame is recycled. */
    private class Open(val id: String, val pkg: String, val cls: String, val page: IntArray)
    @Volatile private var openNow: List<Open> = emptyList()

    /** Crops of one frame: [first] by cover index (covers that are new), [after] by item id (places no longer covered). */
    class Pixels(val first: Map<Int, Bitmap>, val after: Map<String, Bitmap>)

    private fun dir(c: Context) = File(c.filesDir, "coverlog").apply { mkdirs() }

    private fun page(r: Rect, anchorY: Float) = intArrayOf(r.left, r.top + anchorY.toInt(), r.right, r.bottom + anchorY.toInt())

    private fun wants(s: CoverScan, own: String) = enabled && !ReportBuffer.paused && s.pkg != own && ReportBuffer.allowed(s.pkg)

    /** Worker thread, before the frame is recycled. [off]: screen -> bitmap offset. Null when no cover opens or closes. */
    fun pixels(c: Context, bmp: Bitmap, off: Rect, s: CoverScan): Pixels? {
        if (!wants(s, c.packageName)) return null
        val open = openNow.filter { it.pkg == s.pkg }
        if (s.covers.isEmpty() && open.isEmpty()) return null
        val covers = s.covers.map { page(it, s.anchorY) }
        val first = HashMap<Int, Bitmap>()
        covers.forEachIndexed { i, r ->
            if (open.none { it.cls == s.windowCls && CoverHold.samePhoto(it.page, r) }) crop(bmp, off, r, s.anchorY)?.let { first[i] = it }
        }
        val after = HashMap<String, Bitmap>()
        for (o in open) if (covers.none { CoverHold.samePhoto(it, o.page) }) crop(bmp, off, o.page, s.anchorY)?.let { after[o.id] = it }
        return if (first.isEmpty() && after.isEmpty()) null else Pixels(first, after)
    }

    private fun crop(bmp: Bitmap, off: Rect, page: IntArray, anchorY: Float): Bitmap? {
        val r = Rect(page[0] - off.left, page[1] - anchorY.toInt() - off.top, page[2] - off.left, page[3] - anchorY.toInt() - off.top)
        if (!r.intersect(0, 0, bmp.width, bmp.height) || r.width() < 16 || r.height() < 16) return null
        val k = minOf(1f, MAX_SIDE.toFloat() / max(r.width(), r.height()))
        val cut = Bitmap.createBitmap(bmp, r.left, r.top, r.width(), r.height())
        // createBitmap may hand back the source itself for a full-frame box, and the caller recycles the source.
        val out = if (k < 1f) Bitmap.createScaledBitmap(cut, max(1, (r.width() * k).roundToInt()), max(1, (r.height() * k).roundToInt()), true)
            else if (cut === bmp) bmp.copy(Bitmap.Config.ARGB_8888, false) else cut
        if (cut !== bmp && cut !== out) cut.recycle()
        return out
    }

    /** Main thread, after the scan's covers are on screen. [shown], [waiting]: screen coordinates at the scan's anchor. */
    fun onCovers(c: Context, s: CoverScan, px: Pixels?, shown: List<IntArray>, waiting: List<IntArray>) {
        if (!wants(s, c.packageName)) return
        if (shown.isEmpty() && waiting.isEmpty() && tracker.open.isEmpty()) return
        val dy = s.anchorY.toInt()
        fun paged(r: IntArray) = intArrayOf(r[0], r[1] + dy, r[2], r[3] + dy)
        val covers = s.covers.map { page(it, s.anchorY) }
        val now = SystemClock.uptimeMillis()
        val touched = tracker.applied(s.pkg, s.windowCls, now, shown.map(::paged), waiting.map(::paged), page(s.content, s.anchorY))
        for (e in touched) {
            val fresh = e.id !in records && e.state != CoverTracker.State.CLOSED
            if (fresh) {
                val i = covers.indexOfFirst { it.contentEquals(e.page) }
                val img = px?.first?.get(i)
                records[e.id] = JSONObject().apply {
                    put("id", e.id); put("pkg", e.pkg); put("window", e.cls)
                    put("at", System.currentTimeMillis())
                    put("app_version", BuildConfig.VERSION_NAME)
                    put("level", s.level); put("sensitivity", s.sensitivity)
                    put("nude_gate", s.nudeGate.toDouble())
                    put("thresholds", thresholds(s.thresholds))
                    put("first", look(s, e.page))
                    put("image_a", img != null)
                }
                if (img != null) save(c, "${e.id}_a.jpg", img)
                if (opened++ % PRUNE_EVERY == 0) prune(c)
            } else if (e.state == CoverTracker.State.CLOSED) {
                val img = px?.after?.get(e.id)?.takeIf { e.end != CoverTracker.End.LEFT && e.end != CoverTracker.End.SCROLLED }
                records[e.id]?.apply {
                    if (e.end != CoverTracker.End.LEFT) put("last", look(s, e.page))
                    put("image_b", img != null)
                }
                if (img != null) save(c, "${e.id}_b.jpg", img)
            }
            write(c, e)
        }
        publish()
    }

    fun onReleased(c: Context) = update(c) { tracker.released(it) }
    fun onCleared(c: Context) = update(c) { tracker.cleared(it) }

    private fun update(c: Context, change: (Long) -> List<CoverTracker.Item>) {
        if (tracker.open.isEmpty()) return
        for (e in change(SystemClock.uptimeMillis())) write(c, e)
        publish()
    }

    private fun publish() { openNow = tracker.open.map { Open(it.id, it.pkg, it.cls, it.page) } }

    fun thresholds(t: ModestyThresholds) = JSONObject().apply {
        put("nude", t.nude.toDouble()); put("nude_no_woman", t.nudeNoWoman.toDouble())
        put("nude_l2", t.nudeL2.toDouble()); put("nude_no_woman_l2", t.nudeNoWomanL2.toDouble())
        put("strong", t.strong.toDouble()); put("strong_small", t.strongSmall.toDouble())
        put("reveal", t.reveal.toDouble()); put("casual", t.casual.toDouble())
        put("woman_seen", t.womanSeen.toDouble())
    }

    /** What this scan thought of a place: why it ran, and the best-matching region's box and scores (absent: no region there). */
    private fun look(s: CoverScan, page: IntArray) = JSONObject().apply {
        put("reason", s.reason); put("trigger", s.trigger)
        put("motion_to_frame_ms", s.motionToFrameMs); put("capture_ms", s.captureMs)
        val hit = s.scores.firstOrNull { (r, _) -> page(r, s.anchorY).contentEquals(page) }
            ?: s.scores.filter { (r, _) -> CoverHold.samePhoto(page(r, s.anchorY), page) }.maxByOrNull { (r, _) -> r.width().toLong() * r.height() }
        hit?.let { (r, v) ->
            put("box", JSONArray(listOf(r.left, r.top, r.right, r.bottom)))
            put("scores", JSONObject().apply {
                put("woman", v.woman.toDouble()); put("casual", v.casual.toDouble()); put("reveal", v.reveal.toDouble())
                put("man", v.manPartial.toDouble()); put("nude", v.nude.toDouble()); put("strong", v.strong.toDouble())
                put("child", v.child.toDouble()); if (v.face >= 0f) put("face", v.face.toDouble())
            })
        }
    }

    private fun write(c: Context, e: CoverTracker.Item) {
        val j = records[e.id] ?: return
        j.put("state", e.state.name.lowercase(Locale.US)); j.put("waited", e.waited); j.put("was_shown", e.shownAt > 0)
        j.put("shown_ms", e.shownMs); j.put("blinks", e.blinks); j.put("gap_ms", e.gapMs)
        j.put("flash", e.flash)
        if (e.end != null) {
            j.put("end", e.end); j.put("life_ms", e.endedAt - e.firstAt)
            records.remove(e.id)
            if (e.flash != "no" || e.end == CoverTracker.End.DENIED) Log.i(TAG, "cover log: ${e.id} end=${e.end} flash=${e.flash} shown=${e.shownMs}ms")
        }
        val text = j.toString()
        writer.execute { runCatching { File(dir(c), "${e.id}.json").writeText(text) }.onFailure { Log.w(TAG, "cover log", it) } }
    }

    private fun save(c: Context, name: String, img: Bitmap) = writer.execute {
        runCatching { File(dir(c), name).outputStream().use { img.compress(Bitmap.CompressFormat.JPEG, 85, it) } }
            .onFailure { Log.w(TAG, "cover log", it) }
        img.recycle()
    }

    /** Oldest records first: too old, too many, too big. */
    fun prune(c: Context) = writer.execute {
        runCatching {
            val byId = (dir(c).listFiles() ?: emptyArray()).groupBy { it.name.substringBefore('.').substringBefore('_') }
            val cutoff = System.currentTimeMillis() - MAX_AGE_MS
            var n = 0; var bytes = 0L
            for ((_, files) in byId.toSortedMap(compareByDescending { it })) {   // ids start with the date
                n++; bytes += files.sumOf { it.length() }
                if (n > MAX_RECORDS - PRUNE_EVERY || bytes > MAX_BYTES || files.maxOf { it.lastModified() } < cutoff) files.forEach { it.delete() }
            }
        }.onFailure { Log.w(TAG, "cover log prune", it) }
    }

    fun deleteAll(c: Context) = writer.execute { dir(c).deleteRecursively() }
}
