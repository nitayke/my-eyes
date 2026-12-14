package app.filterspike

/**
 * The opt-in daily report (spec 6.2.8), pure Kotlin so the unit tests run on the JVM. The field list in
 * docs/metrics.md is the contract: [MetricsReport.toJson] writes exactly those fields and nothing else, and the
 * server (supabase/functions/metrics/schema.ts) rejects a report with any other field. No identifier of any kind,
 * no package names (apps outside [ReportApp] are only counted as "other"), no times, only the reported day's date.
 */

/** The six apps reported by name (developer, 14 Dec 2026); every other app is [OTHER], without its package. */
enum class ReportApp(val key: String, val packages: Set<String>) {
    INSTAGRAM("instagram", setOf("com.instagram.android", "com.instagram.lite")),
    FACEBOOK("facebook", setOf("com.facebook.katana", "com.facebook.lite")),
    TIKTOK("tiktok", setOf("com.zhiliaoapp.musically", "com.ss.android.ugc.trill")),
    YOUTUBE("youtube", setOf("com.google.android.youtube")),
    CHROME("chrome", setOf("com.android.chrome")),
    WHATSAPP("whatsapp", setOf("com.whatsapp", "com.whatsapp.w4b")),
    OTHER("other", emptySet());

    companion object {
        fun of(pkg: String?): ReportApp = entries.firstOrNull { pkg != null && pkg in it.packages } ?: OTHER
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
    val appCovers = IntArray(ReportApp.entries.size)
    val appReveals = IntArray(ReportApp.entries.size)
    val appRevealsHold = IntArray(ReportApp.entries.size)
    val appRecovers = IntArray(ReportApp.entries.size)
    val latency = MsHistogram()
    val infer = MsHistogram()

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
    )

    private fun arrays() = listOf(
        "appCovers" to appCovers, "appReveals" to appReveals, "appRevealsHold" to appRevealsHold,
        "appRecovers" to appRecovers, "latency" to latency.counts, "infer" to infer.counts,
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
            for ((k, a) in c.arrays()) {
                val vs = m[k]?.split(',')?.map { it.toInt() } ?: continue
                if (vs.size == a.size) vs.forEachIndexed { j, v -> a[j] = v }
            }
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
    val blockMen: Boolean,
    val daysSinceInstall: Int,
    val activeDays7: Int,
    val serviceEnabled: Boolean,
)

object MetricsReport {
    const val SCHEMA = 1

    /** The exact top-level fields of schema 1, in the order they are written (docs/metrics.md). */
    val FIELDS = listOf(
        "schema", "day", "app_version", "model_version", "android_sdk", "device_model", "level", "block_men",
        "days_since_install", "active_days_7", "service_enabled",
        "scans", "new_regions", "covers", "covered_unclassified", "reveals", "reveals_hold", "recovers",
        "latency_p50", "latency_p90", "infer_p50", "infer_p90", "throttled", "discarded", "reconnects", "apps",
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
     * Every value is a number, a boolean, null, a cleaned version string or the date.
     */
    fun toJson(e: ReportEnvelope, c: DayCounts): String {
        val v: List<Pair<String, String>> = listOf(
            "schema" to SCHEMA.toString(),
            "day" to str(e.day),
            "app_version" to str(clean(e.appVersion, 40)),
            "model_version" to str(clean(e.modelVersion, 40)),
            "android_sdk" to e.androidSdk.toString(),
            "device_model" to str(clean(e.deviceModel, 60, allowSpace = true)),
            "level" to e.level.coerceIn(0, 4).toString(),
            "block_men" to e.blockMen.toString(),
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
            "apps" to apps(c),
        )
        check(v.map { it.first } == FIELDS)
        return v.joinToString(",\n", prefix = "{\n", postfix = "\n}") { (k, x) -> "  \"$k\": $x" }
    }

    private fun apps(c: DayCounts): String = ReportApp.entries.joinToString(",\n", prefix = "{\n", postfix = "\n  }") { a ->
        val i = a.ordinal
        "    \"${a.key}\": {\"covers\": ${c.appCovers[i]}, \"reveals\": ${c.appReveals[i]}, " +
            "\"reveals_hold\": ${c.appRevealsHold[i]}, \"recovers\": ${c.appRecovers[i]}}"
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
