package app.filterspike

import android.graphics.Rect

/**
 * A rectangle to cover on screen. [reason]: debug text (scores). [why]: what the model saw, in the user's words (cover caption,
 * skip notice); [score]: the score that triggered it, 0 if none. [blur]: heavily blurred pixels
 * of the covered area (see [Blur]); null draws an opaque cover.
 * [openable]: the app's own text and buttons may be cut out of this cover (never when the nudity
 * score passed its threshold, never for an unclassified photo). [holes]: those cut-outs, in
 * display coordinates like [rect] (see `FilterService.chromeHoles`).
 */
data class CoverRect(
    val rect: Rect, val reason: String, val blur: android.graphics.Bitmap? = null,
    val why: String = "", val score: Float = 0f,
    val openable: Boolean = false, val holes: List<Rect> = emptyList(),
)
