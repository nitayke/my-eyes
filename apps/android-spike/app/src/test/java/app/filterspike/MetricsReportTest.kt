package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The opt-in daily report (spec 6.2.8): only the fields of docs/metrics.md, no identifiers, no package names. */
class MetricsReportTest {

    private fun envelope(model: String = "Xiaomi 23129RN51X") = ReportEnvelope(
        day = "2026-12-20", appVersion = "0.5.0-beta1", modelVersion = "full_f6", androidSdk = 34,
        deviceModel = model, level = 2, daysSinceInstall = 17, activeDays7 = 5,
        serviceEnabled = true,
    )

    private fun busyDay(): DayCounts = DayCounts(20442).apply {
        scans = 900; newRegions = 400; covers = 30; coveredUnclassified = 2; reveals = 4; revealsHold = 1
        recovers = 1; throttled = 3; discarded = 12; reconnects = 1
        cpuMs = 754_321; screenOnMs = 3 * 3_600_000 + 59_999; hotScans = 40
        appCovers[ReportApps.of("com.instagram.android")] = 20; appCovers[ReportApps.OTHER] = 10
        appReveals[ReportApps.of("com.instagram.android")] = 4
        appScans[ReportApps.of("com.instagram.android")] = 500; appScans[ReportApps.OTHER] = 400
        repeat(10) { latency.add(250L + it * 20); infer.add(40L) }
    }

    /** Top-level keys of the report, in order (a tiny parser is enough: one field per line). */
    private fun topKeys(json: String): List<String> =
        json.lines().filter { it.startsWith("  \"") && !it.startsWith("    ") }.map { it.trim().substringAfter('"').substringBefore('"') }

    private val allQuotedKeys = Regex("\"([a-z_0-9]+)\":")

    @Test fun reportHasExactlyTheListedFields() {
        val json = MetricsReport.toJson(envelope(), busyDay())
        assertEquals(MetricsReport.FIELDS, topKeys(json))
        val apps = ReportApps.LIST.map { it.key } + ReportApps.OTHER_KEY
        val allowed = MetricsReport.FIELDS + MetricsReport.APP_FIELDS + apps
        val used = allQuotedKeys.findAll(json).map { it.groupValues[1] }.toSet()
        assertTrue("unexpected keys: ${used - allowed.toSet()}", allowed.containsAll(used))
        assertEquals(setOf("instagram", "other"), apps.filter { "\"$it\":" in json }.toSet())
    }

    @Test fun noIdentifierOrPackageName() {
        val json = MetricsReport.toJson(envelope(), busyDay())
        for (bad in listOf("id\"", "uuid", "install_id", "android_id", "com.", "http", "T0", "time")) {
            assertFalse("found $bad", json.contains(bad))
        }
    }

    @Test fun otherAppsAreCountedAsOtherWithoutTheirName() {
        assertEquals(ReportApps.OTHER, ReportApps.of("com.example.secretchat"))
        assertEquals(ReportApps.OTHER, ReportApps.of(null))
        assertEquals(ReportApps.indexOfKey("whatsapp"), ReportApps.of("com.whatsapp"))
        assertEquals(ReportApps.indexOfKey("haaretz"), ReportApps.of("com.themarker"))
        assertEquals(ReportApps.LIST.size, ReportApps.LIST.map { it.key }.toSet().size)
    }

    /** Top 6 by covers (ties by scans); the rest, allowlisted or not, summed into "other" without a name. */
    @Test fun onlyTheTopSixAreNamed() {
        val c = DayCounts(20442)
        val keys = listOf("instagram", "facebook", "tiktok", "youtube", "chrome", "whatsapp", "telegram", "ynet")
        keys.forEachIndexed { n, k ->
            val i = ReportApps.indexOfKey(k)
            c.appCovers[i] = 10 - n; c.appScans[i] = 1; c.appReveals[i] = 1
        }
        // Three apps tie at 3 covers: scans decide (chrome 9 > ynet 2 > telegram 1), so chrome takes the last place.
        for ((k, scans) in listOf("chrome" to 9, "ynet" to 2, "telegram" to 1)) {
            c.appCovers[ReportApps.indexOfKey(k)] = 3; c.appScans[ReportApps.indexOfKey(k)] = scans
        }
        c.appCovers[ReportApps.OTHER] = 7; c.appReveals[ReportApps.OTHER] = 2   // e.g. a gallery: never named
        val json = MetricsReport.toJson(envelope(), c)
        val named = MetricsReport.topApps(c).map { ReportApps.LIST[it].key }
        assertEquals(listOf("instagram", "facebook", "tiktok", "youtube", "whatsapp", "chrome"), named)
        // other = telegram (3) + ynet (3) + not allowlisted (7) covers; reveals 1 + 1 + 2
        assertTrue(json, json.contains("\"other\": {\"covers\": 13, \"reveals\": 4,"))
        assertFalse(json.contains("telegram")); assertFalse(json.contains("ynet"))
        assertEquals(c.appCovers.sum(), Regex("\"covers\": (\\d+)").findAll(json.substringAfter("\"apps\"")).sumOf { it.groupValues[1].toInt() })
    }

    @Test fun unusedAppsAreNotNamed() {
        val c = DayCounts(20442)
        c.appScans[ReportApps.indexOfKey("kikar")] = 3
        assertEquals(listOf(ReportApps.indexOfKey("kikar")), MetricsReport.topApps(c))
        assertEquals(emptyList<Int>(), MetricsReport.topApps(DayCounts(20442)))
    }

    private fun appsSum(json: String, field: String): Int =
        Regex("\"$field\": (\\d+)").findAll(json.substringAfter("\"apps\"")).sumOf { it.groupValues[1].toInt() }

    private fun total(json: String, field: String): Int =
        Regex("^  \"$field\": (\\d+)", RegexOption.MULTILINE).find(json)!!.groupValues[1].toInt()

    private fun assertAppsAddUp(json: String) {
        for (f in MetricsReport.APP_FIELDS) assertEquals("$f in apps vs total\n$json", total(json, f), appsSum(json, f))
    }

    /** sum(apps[*].x) == x for covers, reveals, reveals_hold and recovers, whatever was counted where. */
    @Test fun perAppCountsAlwaysAddUpToTotals() {
        val rnd = java.util.Random(7)
        repeat(200) {
            val c = DayCounts(20442)
            repeat(rnd.nextInt(60)) {
                // Like DailyMetrics: every event counts once in the total and once in one app (unknown -> other).
                val pkg = listOf(null, "", "com.android.launcher", "app.enay", "com.instagram.android",
                    "com.zhiliaoapp.musically", "com.facebook.katana", "com.google.android.youtube", "com.goldtouch.ynet",
                    "kikar.hashabat", "com.whatsapp", "com.android.chrome", "org.telegram.messenger")[rnd.nextInt(13)]
                val i = ReportApps.of(pkg)
                when (rnd.nextInt(5)) {
                    0, 1 -> { val n = rnd.nextInt(4); c.covers += n; c.appCovers[i] += n; c.appScans[i]++ }
                    2 -> { c.reveals++; c.appReveals[i]++ }
                    3 -> { c.revealsHold++; c.appRevealsHold[i]++ }
                    else -> { c.recovers++; c.appRecovers[i]++ }
                }
            }
            assertAppsAddUp(MetricsReport.toJson(envelope(), c))
        }
    }

    /** Counts stored by the build with six fixed apps (7 per-app slots) still add up: the per-app part is "other". */
    @Test fun oldStoredFormatStillAddsUp() {
        val old = "day=20442\ncovers=17\nreveals=2\nappCovers=0,5,8,1,0,0,3\nappReveals=0,0,0,2,0,0,0\n"
        val c = DayCounts.parse(old)!!
        val json = MetricsReport.toJson(envelope(), c)
        assertAppsAddUp(json)
        assertTrue(json, json.contains("\"other\": {\"covers\": 17, \"reveals\": 2,"))
        // New counts after the upgrade go to their apps; the old part stays in "other".
        c.covers += 8; c.appCovers[ReportApps.indexOfKey("tiktok")] += 8; c.appScans[ReportApps.indexOfKey("tiktok")]++
        val after = MetricsReport.toJson(envelope(), c)
        assertAppsAddUp(after)
        assertTrue(after, after.contains("\"tiktok\": {\"covers\": 8,"))
    }

    /** The allowlist lives in the code, the server schema and docs/metrics.md: they must match. */
    @Test fun allowlistMatchesServerAndDocs() {
        val keys = ReportApps.LIST.map { it.key }
        val ts = java.io.File("../../../supabase/functions/metrics/schema.ts").readText()
        val tsKeys = Regex("\"([a-z0-9_]+)\"").findAll(ts.substringAfter("export const APPS = [").substringBefore("]"))
            .map { it.groupValues[1] }.toList()
        assertEquals(keys, tsKeys)
        val doc = java.io.File("../../../docs/metrics.md").readText()
        for (k in keys) assertTrue("docs/metrics.md lacks `$k`", doc.contains("`$k`"))
    }

    @Test fun freeTextCannotRideAlongInStrings() {
        val json = MetricsReport.toJson(envelope(model = "Pixel \"8\"\n{evil: 1}"), busyDay())
        assertTrue(json.contains("\"device_model\": \"Pixel _8___evil_ 1_\""))
        assertEquals(MetricsReport.FIELDS, topKeys(json))
    }

    @Test fun batteryProxiesInWholeUnits() {
        val json = MetricsReport.toJson(envelope(), busyDay())
        assertTrue(json.contains("\"cpu_sec\": 754,"))
        assertTrue(json.contains("\"screen_on_min\": 180,"))
        assertTrue(json.contains("\"hot_scans\": 40,"))
        assertTrue(json.contains("\"schema\": 2,"))
    }

    @Test fun emptyDayHasNullPercentiles() {
        val json = MetricsReport.toJson(envelope(), DayCounts(20442))
        assertTrue(json.contains("\"latency_p50\": null"))
        assertTrue(json.contains("\"scans\": 0"))
    }

    @Test fun percentilesFromHistogram() {
        val h = MsHistogram()
        listOf(100L, 200L, 300L, 400L, 2000L).forEach(h::add)
        assertEquals(305, h.percentile(0.5))     // bucket 300-310 ms
        assertEquals(405, h.percentile(0.9))     // rank (5-1)*0.9 = 3 -> 400 ms
        assertNull(MsHistogram().percentile(0.5))
        h.add(99_999)
        assertEquals(5000, MsHistogram.middle(MsHistogram.index(99_999)))
    }

    @Test fun serializeRoundTrip() {
        val c = busyDay()
        val back = DayCounts.parse(c.serialize())!!
        assertEquals(MetricsReport.toJson(envelope(), c), MetricsReport.toJson(envelope(), back))
        assertNull(DayCounts.parse("garbage"))
    }

    @Test fun onlyYesterdayOnceAndOnlyAfterConsent() {
        val today = 20443L
        assertEquals(today - 1, MetricsReport.dayToSend(today, lastSentDay = Long.MIN_VALUE, consentDay = today - 5))
        assertNull(MetricsReport.dayToSend(today, lastSentDay = today - 1, consentDay = today - 5))   // sent already
        assertNull(MetricsReport.dayToSend(today, lastSentDay = Long.MIN_VALUE, consentDay = null))  // no consent
        assertNull(MetricsReport.dayToSend(today, lastSentDay = Long.MIN_VALUE, consentDay = today)) // consent today
        assertEquals(today - 1, MetricsReport.dayToSend(today, lastSentDay = today - 9, consentDay = today - 1))
    }

    /** Written for the server-side check (node + supabase/functions/metrics/schema.ts), see supabase/README.md. */
    @Test fun writeSampleForServerCheck() {
        java.io.File("build/metrics_report_sample.json").writeText(MetricsReport.toJson(envelope(), busyDay()))
        java.io.File("build/metrics_report_empty.json").writeText(MetricsReport.toJson(envelope(), DayCounts(20442)))
    }

    @Test fun latencyOnlyForTheFirstCoverAfterAMotion() {
        val t = CoverTimer()
        assertEquals(700L, t.latency(1000, 1700, quiet = false, newCover = true, waits = false))
        assertNull(t.latency(1000, 9000, quiet = false, newCover = true, waits = false))   // a later look, same motion
        assertNull(t.latency(20000, 29000, quiet = true, newCover = true, waits = false))  // content changed on its own
        assertNull(t.latency(30000, 30400, quiet = false, newCover = false, waits = false))
        assertNull(t.latency(30000, 39000, quiet = false, newCover = true, waits = false))  // the first look covered nothing
        assertNull(t.latency(40000, 40400, quiet = false, newCover = false, waits = true))
        assertEquals(900L, t.latency(40000, 40900, quiet = false, newCover = true, waits = false))  // after the second look
    }

    @Test fun activeDaysInLastSeven() {
        assertEquals(3, MetricsReport.activeDays7(listOf(100L, 99L, 94L, 93L, 101L), 100L))
    }
}
