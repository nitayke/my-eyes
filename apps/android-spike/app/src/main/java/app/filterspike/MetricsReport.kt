package app.filterspike

/**
 * The opt-in daily report (spec 6.2.8), pure Kotlin so the unit tests run on the JVM. The field list in
 * docs/metrics.md is the contract: [MetricsReport.toJson] writes exactly those fields and nothing else, and the
 * server (supabase/functions/metrics/schema.ts) rejects a report with any other field. No identifier of any kind,
 * no package names (only short keys of [ReportApps], at most six, the rest as "other"), no times, only the date.
 */

/**
 * The closed allowlist of photo-heavy apps that may be named in a report (user, 15 Dec 2026). Each report names at
 * most [TOP_N] of them, the day's top apps by covers ([MetricsReport.topApps]); every other app, and allowlisted apps
 * outside the top, are summed into "other" without a name. A package that is not listed here is never sent.
 * Keep in step with `supabase/functions/metrics/schema.ts` (APPS) and docs/metrics.md section 4: a unit test checks both.
 * Packages: global apps as published on Play; the Israeli ones checked on APK mirror listings (15 Dec 2026).
 */
object ReportApps {
    class App(val key: String, val packages: Set<String>)

    val LIST: List<App> = listOf(
        App("instagram", setOf("com.instagram.android", "com.instagram.lite")),
        App("facebook", setOf("com.facebook.katana", "com.facebook.lite")),
        App("tiktok", setOf("com.zhiliaoapp.musically", "com.ss.android.ugc.trill")),
        App("youtube", setOf("com.google.android.youtube")),
        App("chrome", setOf("com.android.chrome")),
        App("whatsapp", setOf("com.whatsapp", "com.whatsapp.w4b")),
        App("telegram", setOf("org.telegram.messenger", "org.telegram.messenger.web")),
        App("samsung_internet", setOf("com.sec.android.app.sbrowser")),
        App("firefox", setOf("org.mozilla.firefox")),
        App("edge", setOf("com.microsoft.emmx")),
        App("opera", setOf("com.opera.browser", "com.opera.mini.native")),
        App("brave", setOf("com.brave.browser")),
        App("pinterest", setOf("com.pinterest")),
        App("snapchat", setOf("com.snapchat.android")),
        App("x", setOf("com.twitter.android")),
        App("reddit", setOf("com.reddit.frontpage")),
        App("threads", setOf("com.instagram.barcelona")),
        App("google", setOf("com.google.android.googlequicksearchbox")),
        App("messenger", setOf("com.facebook.orca")),
        App("linkedin", setOf("com.linkedin.android")),
        App("yad2", setOf("com.goldtouch.ct.yad2")),
        App("ynet", setOf("com.goldtouch.ynet")),
        App("walla", setOf("com.walla")),
        App("n12", setOf("com.keshet.mako.VOD")),
        App("kan", setOf("com.applicaster.il.ch1")),
        App("haaretz", setOf("com.haaretz", "com.themarker")),
        App("kikar", setOf("kikar.hashabat")),
        App("bhol", setOf("co.pushapp.bholapp")),
        App("srugim", setOf("com.gaiamobile.serugim")),
        App("aliexpress", setOf("com.alibaba.aliexpresshd")),
        App("temu", setOf("com.einnovation.temu")),
        App("shein", setOf("com.zzkko")),
        App("amazon", setOf("com.amazon.mShop.android.shopping")),
    )
    const val OTHER_KEY = "other"
    /** Index of "other" in the per-app arrays (after the allowlist). */
    val OTHER: Int = LIST.size
    val SIZE: Int = LIST.size + 1
    const val TOP_N = 6

    private val byPackage: Map<String, Int> =
        LIST.withIndex().flatMap { (i, a) -> a.packages.map { it to i } }.toMap()

    /** The allowlist index of [pkg], or [OTHER]. */
    fun of(pkg: String?): Int = pkg?.let { byPackage[it] } ?: OTHER

    fun indexOfKey(key: String): Int = LIST.indexOfFirst { it.key == key }.let { if (it < 0) OTHER else it }
}

/**
 * Which scans count in the latency histogram: the first cover that appears after a motion of the user. Other scans (content
 * that changes on its own, watching a video, another look at the same screen) may run long after that motion, so the time
 * since it says nothing about how slow the filter was.
 */
class CoverTimer {
    private var doneMotionAt = 0L

    /**
     * The latency to record for a finished scan, or null. [quiet]: no motion led to this scan. [newCover]: it put up a cover
     * that was not there. [waits]: a cover waits for a second look, which then carries the time of this motion.
     */
    fun latency(motionAt: Long, shownAt: Long, quiet: Boolean, newCover: Boolean, waits: Boolean): Long? {
        if (quiet || motionAt == 0L || motionAt == doneMotionAt || (!newCover && waits)) return null
        doneMotionAt = motionAt
        return if (newCover) shownAt - motionAt else null
    }
}

/**
 * Scan and inference times of one day as a fixed histogram, so the day's p50/p90 survive a process restart
 * without keeping every value: 10 ms buckets below 1 s, 50 ms buckets up to 5 s, then one overflow bucket.
 */
class MsHistogram(val counts: IntArray = IntArray(SIZE)) {
    fun add(ms: Long) { counts[index(ms)]++ }

    val total: Int get() = counts.sum()

    /** The bucket's middle at rank (n-1)*p, like [Metrics.summary]; null with no values. */
    fun percentile(p: Double): Int? {
        val n = total
        if (n == 0) return null
        val rank = ((n - 1) * p).toInt()
        var seen = 0
        for (i in counts.indices) {
            seen += counts[i]
            if (seen > rank) return middle(i)
        }
        return middle(counts.size - 1)
    }

    companion object {
        const val SIZE = 181
        fun index(ms: Long): Int = when {
            ms < 0 -> 0
            ms < 1000 -> (ms / 10).toInt()
            ms < 5000 -> 100 + ((ms - 1000) / 50).toInt()
            else -> SIZE - 1
        }
        fun middle(i: Int): Int = when {
            i < 100 -> i * 10 + 5
            i < SIZE - 1 -> 1000 + (i - 100) * 50 + 25
            else -> 5000
        }
    }
}

/** One day's counters, on the phone. [day] is the local epoch day. */
class DayCounts(val day: Long) {
    var scans = 0
    var newRegions = 0
    var covers = 0
    var coveredUnclassified = 0
    var reveals = 0
    var revealsHold = 0
    var recovers = 0
    var throttled = 0
    var discarded = 0
    var reconnects = 0
    /** Schema 2 (user, 17 Dec 2026), the battery proxies: CPU time of our process (all threads), screen-on time while
     *  the filter ran, and scans made while the phone reported thermal throttling (moderate or worse). */
    var cpuMs = 0
    var screenOnMs = 0
    var hotScans = 0
    /** Per app, indexed by [ReportApps.of] (the allowlist, then "other"). [appScans] only ranks apps; never sent. */
    val appCovers = IntArray(ReportApps.SIZE)
    val appReveals = IntArray(ReportApps.SIZE)
    val appRevealsHold = IntArray(ReportApps.SIZE)
    val appRecovers = IntArray(ReportApps.SIZE)
    val appScans = IntArray(ReportApps.SIZE)
    val latency = MsHistogram()
    val infer = MsHistogram()

    /**
     * Keeps the invariant the report relies on: for covers, reveals, long-press reveals and re-covers, the per-app
     * counts sum to the day's total. A count no app can claim (e.g. per-app data stored by an older build with
     * another app list) goes to "other"; a total smaller than its per-app sum is raised to it. Idempotent.
     */
    fun reconcile() {
        fun fix(total: Int, a: IntArray): Int {
            val sum = a.sum()
            if (total > sum) a[ReportApps.OTHER] += total - sum
            return maxOf(total, sum)
        }
        covers = fix(covers, appCovers)
        reveals = fix(reveals, appReveals)
        revealsHold = fix(revealsHold, appRevealsHold)
        recovers = fix(recovers, appRecovers)
    }

    /** A compact local text form (SharedPreferences); never sent. */
    fun serialize(): String = buildString {
        append("day=").append(day).append('\n')
        for ((k, v) in scalars()) append(k).append('=').append(v).append('\n')
        for ((k, a) in arrays()) append(k).append('=').append(a.joinToString(",")).append('\n')
    }

    private fun scalars() = listOf(
        "scans" to scans, "newRegions" to newRegions, "covers" to covers, "coveredUnclassified" to coveredUnclassified,
        "reveals" to reveals, "revealsHold" to revealsHold, "recovers" to recovers, "throttled" to throttled,
        "discarded" to discarded, "reconnects" to reconnects,
        "cpuMs" to cpuMs, "screenOnMs" to screenOnMs, "hotScans" to hotScans,
    )

    private fun arrays() = listOf(
        "appCovers" to appCovers, "appReveals" to appReveals, "appRevealsHold" to appRevealsHold,
        "appRecovers" to appRecovers, "appScans" to appScans, "latency" to latency.counts, "infer" to infer.counts,
    )

    companion object {
        /** Parses [serialize]'s text; null when it is missing or broken (the day then starts from zero). */
        fun parse(s: String?): DayCounts? = runCatching {
            if (s.isNullOrBlank()) return null
            val m = s.lineSequence().filter { '=' in it }.associate { it.substringBefore('=') to it.substringAfter('=') }
            val c = DayCounts(m.getValue("day").toLong())
            fun i(k: String) = m[k]?.toIntOrNull() ?: 0
            c.scans = i("scans"); c.newRegions = i("newRegions"); c.covers = i("covers")
            c.coveredUnclassified = i("coveredUnclassified"); c.reveals = i("reveals"); c.revealsHold = i("revealsHold")
            c.recovers = i("recovers"); c.throttled = i("throttled"); c.discarded = i("discarded")
            c.reconnects = i("reconnects")
            c.cpuMs = i("cpuMs"); c.screenOnMs = i("screenOnMs"); c.hotScans = i("hotScans")
            for ((k, a) in c.arrays()) {
                val vs = m[k]?.split(',')?.map { it.toInt() } ?: continue
                // Another size = stored by a build with another app list (or histogram): dropped here, and the
                // per-app part comes back as "other" through reconcile(), so the totals still add up.
                if (vs.size == a.size) vs.forEachIndexed { j, v -> a[j] = v }
            }
            c.reconcile()
            c
        }.getOrNull()
    }
}

/** The envelope of a report (docs/metrics.md section 1). */
data class ReportEnvelope(
    /** The reported day, ISO yyyy-MM-dd, date only. */
    val day: String,
    val appVersion: String,
    val modelVersion: String,
    val androidSdk: Int,
    val deviceModel: String,
    val level: Int,
    val daysSinceInstall: Int,
    val activeDays7: Int,
    val serviceEnabled: Boolean,
)

object MetricsReport {
    const val SCHEMA = 2

    /** The exact top-level fields of schema 2 (schema 1 plus the three battery proxies), in the order they are written (docs/metrics.md). */
    val FIELDS = listOf(
        "schema", "day", "app_version", "model_version", "android_sdk", "device_model", "level", "block_men",
        "days_since_install", "active_days_7", "service_enabled",
        "scans", "new_regions", "covers", "covered_unclassified", "reveals", "reveals_hold", "recovers",
        "latency_p50", "latency_p90", "infer_p50", "infer_p90", "throttled", "discarded", "reconnects",
        "cpu_sec", "screen_on_min", "hot_scans", "apps",
    )
    val APP_FIELDS = listOf("covers", "reveals", "reveals_hold", "recovers")

    /**
     * Version and device strings keep only plain characters (the server checks the same set), so no free text
     * can ride along in them.
     */
    fun clean(s: String, max: Int, allowSpace: Boolean = false): String {
        val out = s.trim().map { ch ->
            if (ch in 'A'..'Z' || ch in 'a'..'z' || ch in '0'..'9' || ch in "._+-" ||
                (allowSpace && ch in " ()")) ch else '_'
        }.joinToString("").take(max)
        return out.ifEmpty { "unknown" }
    }

    private fun str(s: String) = "\"" + s + "\""   // only [clean]ed strings and ISO dates reach here

    /**
     * The report body, one field per line so the "what was sent" screen shows the exact bytes that were sent.
     * Every value is a number, a boolean, null, a cleaned version string or the date. Calls [DayCounts.reconcile]
     * first, so the per-app counts in `apps` always sum to the top-level totals.
     */
    fun toJson(e: ReportEnvelope, c: DayCounts): String {
        c.reconcile()
        val v: List<Pair<String, String>> = listOf(
            "schema" to SCHEMA.toString(),
            "day" to str(e.day),
            "app_version" to str(clean(e.appVersion, 40)),
            "model_version" to str(clean(e.modelVersion, 40)),
            "android_sdk" to e.androidSdk.toString(),
            "device_model" to str(clean(e.deviceModel, 60, allowSpace = true)),
            "level" to e.level.coerceIn(0, 3).toString(),
            "block_men" to "false",   // the switch is gone (23 Dec 2026); the server's schema still wants the field
            "days_since_install" to e.daysSinceInstall.coerceAtLeast(0).toString(),
            "active_days_7" to e.activeDays7.coerceIn(0, 7).toString(),
            "service_enabled" to e.serviceEnabled.toString(),
            "scans" to c.scans.toString(),
            "new_regions" to c.newRegions.toString(),
            "covers" to c.covers.toString(),
            "covered_unclassified" to c.coveredUnclassified.toString(),
            "reveals" to c.reveals.toString(),
            "reveals_hold" to c.revealsHold.toString(),
            "recovers" to c.recovers.toString(),
            "latency_p50" to c.latency.percentile(0.5).toString(),
            "latency_p90" to c.latency.percentile(0.9).toString(),
            "infer_p50" to c.infer.percentile(0.5).toString(),
            "infer_p90" to c.infer.percentile(0.9).toString(),
            "throttled" to c.throttled.toString(),
            "discarded" to c.discarded.toString(),
            "reconnects" to c.reconnects.toString(),
            "cpu_sec" to (c.cpuMs / 1000).toString(),
            "screen_on_min" to (c.screenOnMs / 60_000).coerceAtMost(24 * 60).toString(),
            "hot_scans" to c.hotScans.toString(),
            "apps" to apps(c),
        )
        check(v.map { it.first } == FIELDS)
        return v.joinToString(",\n", prefix = "{\n", postfix = "\n}") { (k, x) -> "  \"$k\": $x" }
    }

    /**
     * The day's top [ReportApps.TOP_N] allowlisted apps that were used (scanned or counted at all), by covers, then
     * scans, then allowlist order. Fewer when fewer were used.
     */
    fun topApps(c: DayCounts): List<Int> = ReportApps.LIST.indices
        .filter { c.appScans[it] + c.appCovers[it] + c.appReveals[it] + c.appRevealsHold[it] + c.appRecovers[it] > 0 }
        .sortedWith(compareByDescending<Int> { c.appCovers[it] }.thenByDescending { c.appScans[it] }.thenBy { it })
        .take(ReportApps.TOP_N)

    private fun apps(c: DayCounts): String {
        val top = topApps(c)
        fun sum(a: IntArray) = a.indices.filter { it !in top }.sumOf { a[it] }   // "other" + allowlisted outside top
        fun entry(key: String, cov: Int, rev: Int, hold: Int, rec: Int) =
            "    \"$key\": {\"covers\": $cov, \"reveals\": $rev, \"reveals_hold\": $hold, \"recovers\": $rec}"
        val rows = top.map { i ->
            entry(ReportApps.LIST[i].key, c.appCovers[i], c.appReveals[i], c.appRevealsHold[i], c.appRecovers[i])
        } + entry(ReportApps.OTHER_KEY, sum(c.appCovers), sum(c.appReveals), sum(c.appRevealsHold), sum(c.appRecovers))
        return rows.joinToString(",\n", prefix = "{\n", postfix = "\n  }")
    }

    /** Days among the 7 ending on [day] (inclusive) on which the filter ran. */
    fun activeDays7(active: Collection<Long>, day: Long): Int = active.count { it in (day - 6)..day }

    /**
     * Which day to report on [today], if any: always yesterday only, once, and only if consent was given on or
     * before that day (turning consent on resets the day's counts, so counts from before consent are never sent).
     */
    fun dayToSend(today: Long, lastSentDay: Long, consentDay: Long?): Long? {
        val y = today - 1
        if (consentDay == null || consentDay > y) return null
        if (lastSentDay >= y) return null
        return y
    }
}
