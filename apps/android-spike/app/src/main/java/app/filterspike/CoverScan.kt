package app.filterspike

import android.graphics.Rect

/**
 * What one applied scan decided, for [FlavorHooks.onCovers] (the developer build's cover log; built only when
 * [FlavorHooks.wantsCovers]). [scores] and [covers] are boxes in screen coordinates; add [anchorY] to compare scans while the page scrolls.
 */
class CoverScan(
    val pkg: String, val windowCls: String, val reason: String, val trigger: String,
    val level: Int, val sensitivity: String, val thresholds: ModestyThresholds, val nudeGate: Float,
    val scores: List<Pair<Rect, Modesty.Scores>>, val covers: List<Rect>, val content: Rect, val anchorY: Float,
    /** Last motion -> this frame, and how long the capture took (ms). */
    val motionToFrameMs: Long, val captureMs: Long,
    /** For the developer build's scan log: how each of [scores] came to be (same order), and what got no score at all. */
    val notes: List<RegionNote>, val unclassified: List<Rect>, val skippedSmall: Int,
    /** This scan is the second look at covers that waited ([CoverHold]); how long finding and classifying took (ms). */
    val secondLook: Boolean, val findMs: Long, val inferMs: Long,
)

/**
 * One judged region. [source]: "new" (the model ran in this scan), or where a stored score came from: "cache", "memory", "grown", "placed", "kept".
 * [strip]: the edge of the next photo of a carousel, covered only for nudity. [small]: under the small-region limit.
 * [views]: the two answers whose mean decided, when the first was too close to call ([ModestyThresholds.isOpen]).
 */
class RegionNote(val source: String, val strip: Boolean, val small: Boolean, val views: Pair<Modesty.Scores, Modesty.Scores>?)
