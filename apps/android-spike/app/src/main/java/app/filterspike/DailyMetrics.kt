package app.filterspike

import android.content.Context
import android.content.SharedPreferences
import android.os.Build
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.util.Log
import java.net.HttpURLConnection
import java.net.URL
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.util.concurrent.Executors

/**
 * Opt-in aggregated daily metrics (spec 6.2.8, fields: docs/metrics.md, report format: [MetricsReport]).
 *
 * The service counts into today's [DayCounts] in memory and saves it every [SAVE_EVERY_MS] (a killed process loses
 * at most that much). When the day changes, the finished day is kept as "pending". Once a day, with consent, the
 * previous day only is sent ([send]), from the service or the home screen, on a background thread. No WorkManager:
 * it would add RECEIVE_BOOT_COMPLETED, WAKE_LOCK and network-state permissions, and the store build may hold
 * INTERNET only. A day the phone did not get to send (offline all day) is dropped, never sent late.
 *
 * Counting happens always (on the phone only, like [Stats]); sending happens only with consent, and turning
 * consent on starts the day from zero, so nothing counted before consent ever leaves the phone.
 */
object DailyMetrics {
    private const val TAG = "FilterSpike"
    private const val FILE = "daily_metrics"
    private const val CUR = "cur"
    private const val PENDING = "pending"
    private const val ACTIVE = "activeDays"
    /** Only the "agree" button of the consent page sets it. The old key "consent" came from a switch that was on in advance (until
     *  0.6.6), so it is not read any more: those users are asked again ([asked]) and nothing is sent until they agree. */
    private const val CONSENT = "consentAgreed"
    private const val ASKED = "consentAsked"
    private const val CONSENT_DAY = "consentDay"
    private const val LAST_SENT_DAY = "lastSentDay"
    private const val LAST_PAYLOAD = "lastPayload"
    private const val LAST_SENT_ON = "lastSentOn"
    private const val SAVE_EVERY_MS = 30_000L
    /** Between failed attempts (offline, server down). */
    private const val RETRY_MS = 60 * 60_000L

    /** Built into play and spike only; the collector has no INTERNET permission and shows none of this. */
    val available: Boolean get() = BuildConfig.METRICS_ENABLED

    private var cur: DayCounts? = null
    /** [Process.getElapsedCpuTime] at the last sample; 0 at process start, so the first sample takes it all. */
    private var lastCpuMs = 0L
    /** elapsedRealtime of the last screen-on sample while the filter runs, -1 when the screen is off or not filtering. */
    private var screenOnAt = -1L
    @Volatile private var thermal = PowerManager.THERMAL_STATUS_NONE
    private var thermalListening = false
    private var dirty = false
    private var savedAt = 0L
    @Volatile private var lastAttemptAt = 0L
    private val sender = Executors.newSingleThreadExecutor { r -> Thread(r, "metrics").apply { isDaemon = true } }

    private fun prefs(c: Context): SharedPreferences = c.getSharedPreferences(FILE, Context.MODE_PRIVATE)
    private fun today() = LocalDate.now().toEpochDay()

    // ---- consent -------------------------------------------------------------------------------

    fun consented(c: Context): Boolean = available && prefs(c).getBoolean(CONSENT, false)

    /** The consent page was shown once; without an "agree" there, sharing stays off and home does not ask again. */
    fun asked(c: Context): Boolean = prefs(c).getBoolean(ASKED, false)
    fun markAsked(c: Context) = prefs(c).edit().putBoolean(ASKED, true).apply()

    @Synchronized
    fun setConsent(c: Context, on: Boolean) {
        if (!available) return
        val sp = prefs(c)
        if (on == sp.getBoolean(CONSENT, false)) return
        val e = sp.edit().putBoolean(CONSENT, on)
        if (on) {
            // Today starts from zero: nothing counted before consent is ever sent.
            cur = DayCounts(today())
            e.putLong(CONSENT_DAY, today()).putString(CUR, cur!!.serialize()).remove(PENDING)
        } else {
            e.remove(CONSENT_DAY)
        }
        e.apply()
    }

    // ---- counting (service thread or main thread) -----------------------------------------------

    @Synchronized
    private fun day(c: Context): DayCounts {
        val d = today()
        val now = cur ?: (DayCounts.parse(prefs(c).getString(CUR, null)) ?: DayCounts(d)).also { cur = it }
        if (now.day == d) return now
        sampleClocks(now)   // CPU and screen time up to now belong to the day that just ended
        // A new day: keep the finished one as pending (the report sent today is about it), start fresh.
        val fresh = DayCounts(d)
        prefs(c).edit().putString(PENDING, now.serialize()).putString(CUR, fresh.serialize()).apply()
        cur = fresh
        dirty = false
        savedAt = SystemClock.uptimeMillis()
        return fresh
    }

    /** Adds CPU and screen-on time since the last sample to [d]. Call with the lock held. */
    private fun sampleClocks(d: DayCounts) {
        val cpu = Process.getElapsedCpuTime()
        if (cpu >= lastCpuMs) d.cpuMs = (d.cpuMs + (cpu - lastCpuMs)).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        lastCpuMs = cpu
        if (screenOnAt >= 0) {
            val t = SystemClock.elapsedRealtime()
            d.screenOnMs = (d.screenOnMs + (t - screenOnAt)).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
            screenOnAt = t
        }
    }

    /** The filter started: listen to the thermal status and start the screen-on clock if the screen is on. */
    @Synchronized
    fun onFilterStarted(c: Context) {
        val pm = c.getSystemService(PowerManager::class.java) ?: return
        if (!thermalListening) {
            runCatching {
                thermal = pm.currentThermalStatus
                pm.addThermalStatusListener(c.mainExecutor) { thermal = it }
                thermalListening = true
            }
        }
        onScreen(c, pm.isInteractive)
    }

    /** The filter stopped (consent withdrawn, service destroyed): the screen-on clock stops. */
    fun onFilterStopped(c: Context) = onScreen(c, false)

    /** Screen on/off while the filter runs: only that screen time is counted. */
    @Synchronized
    fun onScreen(c: Context, on: Boolean) {
        sampleClocks(day(c))
        screenOnAt = if (on) SystemClock.elapsedRealtime() else -1L
        dirty = true
    }

    private inline fun count(c: Context, f: (DayCounts) -> Unit) {
        synchronized(this) {
            val d = day(c)
            sampleClocks(d)
            f(d)
            dirty = true
            val t = SystemClock.uptimeMillis()
            if (t - savedAt >= SAVE_EVERY_MS) save(c, t)
        }
    }

    @Synchronized
    private fun save(c: Context, t: Long = SystemClock.uptimeMillis()) {
        val now = cur ?: return
        if (!dirty) return
        prefs(c).edit().putString(CUR, now.serialize()).apply()
        dirty = false
        savedAt = t
    }

    /** Writes today's counts now (service shutting down, app going to the background). */
    @Synchronized
    fun flush(c: Context) {
        sampleClocks(day(c)); dirty = true
        save(c)
    }

    fun onScan(c: Context, pkg: String?, latencyMs: Long?, inferMs: Long, newRegions: Int) = count(c) {
        it.scans++; it.appScans[ReportApps.of(pkg)]++; it.newRegions += newRegions; latencyMs?.let { ms -> it.latency.add(ms) }; it.infer.add(inferMs)
        if (thermal >= PowerManager.THERMAL_STATUS_MODERATE) it.hotScans++
    }

    fun onCovers(c: Context, pkg: String?, classified: Int, unclassified: Int) {
        if (classified <= 0 && unclassified <= 0) return
        count(c) {
            it.covers += classified; it.appCovers[ReportApps.of(pkg)] += classified
            it.coveredUnclassified += unclassified
        }
    }

    fun onReveal(c: Context, pkg: String?, sure: Boolean) = count(c) {
        val i = ReportApps.of(pkg)
        if (sure) { it.revealsHold++; it.appRevealsHold[i]++ } else { it.reveals++; it.appReveals[i]++ }
    }

    fun onRecover(c: Context, pkg: String?) = count(c) { it.recovers++; it.appRecovers[ReportApps.of(pkg)]++ }
    fun onThrottled(c: Context) = count(c) { it.throttled++ }
    fun onDiscarded(c: Context) = count(c) { it.discarded++ }
    fun onServiceConnected(c: Context) = count(c) { it.reconnects++ }

    /** The filter ran today (for "active days in the last 7"). Cheap after the first call of the day. */
    @Volatile private var activeMarked = -1L
    fun markActive(c: Context) {
        val d = today()
        if (activeMarked == d) return
        activeMarked = d
        val sp = prefs(c)
        val days = activeDays(sp)
        if (d in days) return
        sp.edit().putString(ACTIVE, (days + d).filter { it > d - 8 }.joinToString(",")).apply()
    }

    private fun activeDays(sp: SharedPreferences): Set<Long> =
        sp.getString(ACTIVE, "")!!.split(',').mapNotNull { it.toLongOrNull() }.toSet()

    // ---- the report -----------------------------------------------------------------------------

    private fun envelope(c: Context, day: Long): ReportEnvelope {
        val p = Prefs(c)
        val zone = ZoneId.systemDefault()
        val installDay = runCatching {
            Instant.ofEpochMilli(c.packageManager.getPackageInfo(c.packageName, 0).firstInstallTime)
                .atZone(zone).toLocalDate().toEpochDay()
        }.getOrDefault(day)
        return ReportEnvelope(
            day = LocalDate.ofEpochDay(day).toString(),
            appVersion = BuildConfig.VERSION_NAME,
            modelVersion = modelVersion(c),
            androidSdk = Build.VERSION.SDK_INT,
            deviceModel = "${Build.MANUFACTURER} ${Build.MODEL}",
            level = p.modestyLevel,
            daysSinceInstall = (day - installDay).toInt(),
            activeDays7 = MetricsReport.activeDays7(activeDays(prefs(c)), day),
            serviceEnabled = Ui.isServiceEnabled(c),
        )
    }

    private var model: String? = null
    private fun modelVersion(c: Context): String = model ?: runCatching {
        val json = c.assets.open("modesty_320.json").bufferedReader().use { it.readText() }
        org.json.JSONObject(json).optString("model", "unknown")
    }.getOrDefault("unknown").also { model = it }

    /** The report about [day] as it stands now (the finished day, or today so far for the preview). */
    @Synchronized
    private fun reportFor(c: Context, day: Long): String {
        sampleClocks(day(c))
        val counts = day(c).takeIf { it.day == day }
            ?: DayCounts.parse(prefs(c).getString(PENDING, null))?.takeIf { it.day == day }
            ?: DayCounts(day)   // no event that day: the report still says the app is installed (retention)
        return MetricsReport.toJson(envelope(c, day), counts)
    }

    /** Today so far, exactly as it would be sent tomorrow if the day ended now. */
    fun previewToday(c: Context): String = reportFor(c, today())

    /** The exact body of the last report that reached the server, and the date it was sent on. */
    fun lastSent(c: Context): Pair<String, String>? {
        val sp = prefs(c)
        val body = sp.getString(LAST_PAYLOAD, null) ?: return null
        return body to (sp.getString(LAST_SENT_ON, "") ?: "")
    }

    /**
     * Sends yesterday's report if it is due (consent, not sent yet, endpoint configured). Cheap to call often:
     * returns at once unless a send is due and no attempt was made in the last hour.
     */
    fun send(c: Context) {
        if (!consented(c) || BuildConfig.METRICS_URL.isEmpty()) return
        val sp = prefs(c)
        val day = MetricsReport.dayToSend(today(), sp.getLong(LAST_SENT_DAY, Long.MIN_VALUE),
            if (sp.contains(CONSENT_DAY)) sp.getLong(CONSENT_DAY, 0) else null) ?: return
        val t = SystemClock.elapsedRealtime()
        if (lastAttemptAt != 0L && t - lastAttemptAt < RETRY_MS) return
        lastAttemptAt = t
        val app = c.applicationContext
        sender.execute { post(app, day) }
    }

    private fun post(c: Context, day: Long) {
        if (!consented(c)) return
        val body = reportFor(c, day)
        val ok = runCatching {
            val conn = URL(BuildConfig.METRICS_URL).openConnection() as HttpURLConnection
            try {
                conn.requestMethod = "POST"
                conn.connectTimeout = 15_000
                conn.readTimeout = 15_000
                conn.doOutput = true
                conn.useCaches = false
                conn.setRequestProperty("Content-Type", "application/json")
                // The default user agent names the Android build; send nothing beyond the report itself.
                conn.setRequestProperty("User-Agent", "metrics/${MetricsReport.SCHEMA}")
                if (BuildConfig.METRICS_KEY.isNotEmpty()) {
                    conn.setRequestProperty("apikey", BuildConfig.METRICS_KEY)
                    conn.setRequestProperty("Authorization", "Bearer ${BuildConfig.METRICS_KEY}")
                }
                conn.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
                conn.responseCode in 200..299
            } finally {
                conn.disconnect()
            }
        }.getOrElse { false }
        Log.i(TAG, "metrics: report for ${LocalDate.ofEpochDay(day)} ${if (ok) "sent" else "not sent"}")
        if (!ok) return
        synchronized(this) {
            prefs(c).edit()
                .putLong(LAST_SENT_DAY, day)
                .putString(LAST_PAYLOAD, body)
                .putString(LAST_SENT_ON, LocalDate.now().toString())
                .remove(PENDING)
                .apply()
        }
    }
}
