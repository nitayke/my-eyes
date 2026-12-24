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
)
