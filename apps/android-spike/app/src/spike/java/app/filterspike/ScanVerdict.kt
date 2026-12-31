package app.filterspike

/**
 * Why the cover rule covered a region, or what stopped it, in one word for [ScanLog]. It only asks [ModestyThresholds.coverKind]
 * again with one thing changed, so it cannot drift from the rule itself. Pure, for JVM tests.
 */
object ScanVerdict {
    /** "nude", "strong", "reveal", "casual": the rule that covers. Otherwise "no: ..." with the first thing that, changed alone, would cover. */
    fun of(th: ModestyThresholds, level: Int, s: Modesty.Scores, small: Boolean, strip: Boolean): String {
        val nude = th.nudeHit(level, s)
        if (th.coverKind(level, s, small) != null) return when {
            nude -> "nude"
            strip -> "no: edge strip"
            th.coverKind(2, s, small) != null -> "strong"
            s.reveal >= th.reveal -> "reveal"
            else -> "casual"
        }
        return when {
            th.coverKind(level, s.copy(child = 0f, face = -1f), small) != null -> "no: small child"
            small && th.coverKind(level, s, false) != null -> "no: small"
            th.coverKind(level, s.copy(woman = 1f), small) != null -> "no: woman"
            level < 2 && th.coverKind(2, s, small) != null -> "no: level 2"
            level < 3 && th.coverKind(3, s, small) != null -> "no: level 3"
            else -> "no: low"
        }
    }

    /** What happened on screen to a region that the rule covers. */
    fun fate(applied: Boolean, waits: Boolean, shown: Boolean): String = when {
        !applied -> "discarded"
        waits -> "waits"
        shown -> "shown"
        else -> "not shown"
    }
}
