package app.filterspike

/**
 * Apps the user chose not to filter (Settings -> "Apps without filtering", spec 3.2.4.1). Separate from the fixed
 * bank / payment / HMO / government list in [FilterService] (spec 3.2.4), which the user cannot edit.
 *
 * Stored as two diffs from [DEFAULTS] (added, removed), so a default added in a later version reaches users who never
 * touched it, and a default the user took off stays off.
 */
object ExcludedApps {
    /**
     * Apps that show no photos of people and no ads, so filtering them only costs battery. Kept strict: anything with
     * ads (Moovit, weather apps), user photos (Google Maps reviews) or contact photos (dialer, contacts) stays filtered;
     * the user can add those. Package names cover stock Android, Pixel, Xiaomi/HyperOS and Samsung.
     */
    val DEFAULTS: Set<String> = setOf(
        // Navigation
        "com.waze",
        // Clock
        "com.google.android.deskclock", "com.android.deskclock", "com.sec.android.app.clockpackage",
        // Calendar
        "com.google.android.calendar", "com.android.calendar", "com.xiaomi.calendar", "com.samsung.android.calendar",
        // Calculator
        "com.google.android.calculator", "com.android.calculator2", "com.miui.calculator",
        "com.sec.android.app.popupcalculator",
        // Sound recorder, compass, authenticator
        "com.google.android.apps.recorder", "com.android.soundrecorder", "com.sec.android.app.voicenote",
        "com.miui.compass", "com.google.android.apps.authenticator2",
    )

    /** The apps that are not filtered now. */
    fun effective(added: Set<String>, removed: Set<String>): Set<String> = (DEFAULTS + added) - removed

    /** The new (added, removed) after the user turned [pkg]'s exclusion on or off. */
    fun withChange(
        added: Set<String>,
        removed: Set<String>,
        pkg: String,
        exclude: Boolean,
    ): Pair<Set<String>, Set<String>> =
        if (exclude) {
            (if (pkg in DEFAULTS) added - pkg else added + pkg) to (removed - pkg)
        } else {
            (added - pkg) to (if (pkg in DEFAULTS) removed + pkg else removed - pkg)
        }
}
