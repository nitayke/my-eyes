package app.filterspike

import android.graphics.Rect

/**
 * One photo area of a scanned frame, as handed to [FlavorHooks.onFrame]: its box in the captured bitmap,
 * the classifier's scores (null when it was not classified: unclassified leftovers, avatar-sized regions)
 * and whether the user saw it covered.
 */
data class FrameRegion(val rect: Rect, val scores: Modesty.Scores?, val covered: Boolean)
