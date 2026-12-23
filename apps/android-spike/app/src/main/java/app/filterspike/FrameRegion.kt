package app.filterspike

import android.graphics.Rect

/**
 * One photo area of a scanned frame, as handed to [FlavorHooks.onFrame]: its box in the captured bitmap,
 * the classifier's scores (null when it was not classified: unclassified leftovers, avatar-sized regions)
 * and whether the user saw it covered. [cause]: its own scores put up a cover (a region can also lie under another
 * region's cover; an error report must name the one that caused it).
 */
data class FrameRegion(val rect: Rect, val scores: Modesty.Scores?, val covered: Boolean,
                       val cause: Boolean = false)
