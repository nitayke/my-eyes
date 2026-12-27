package app.filterspike

import kotlin.math.max
import kotlin.math.min

/**
 * A picture that is opened in WhatsApp is one image for the accessibility tree, also when it is a screenshot with several photos in it. Judged as one, a small photo in it gets lost between the
 * rest, and a hit covers the whole screen (user's reports, 27 Dec 2026). So the photos that the map finds in it are judged one by one. Measured on the PC (`ml/out/auto/duo/wa_split.py`): an exposed photo in a
 * screenshot of a feed is found in 110 of 120 instead of 92; an exposed photo that fills the viewer in 110 of 120 instead of 111.
 */
object Screenshot {
    /** From this share of the screen a picture counts as opened. */
    private const val OPENED = 0.5f

    /** A photo that takes this share of the picture: it is one photo, not a screenshot. */
    private const val ONE_PHOTO = 0.6f

    /** Thinner parts are slices, not photos. */
    private const val MIN_SIDE_PX = 60

    fun isOpened(picture: IntArray, screen: IntArray) = area(picture) > OPENED * area(screen)

    /** The photos inside [picture], out of the regions that the map [found] on the screen; null = it is judged whole. Parts of up to [avatarPx] are never asked about, so they decide nothing. */
    fun parts(picture: IntArray, found: List<IntArray>, avatarPx: Int): List<IntArray>? {
        val parts = found.map { intArrayOf(max(it[0], picture[0]), max(it[1], picture[1]), min(it[2], picture[2]), min(it[3], picture[3])) }
            .filter { max(it[2] - it[0], it[3] - it[1]) > avatarPx && min(it[2] - it[0], it[3] - it[1]) > MIN_SIDE_PX }
        return parts.takeIf { it.isNotEmpty() && it.none { p -> area(p) >= ONE_PHOTO * area(picture) } }
    }

    private fun area(r: IntArray) = max(0, r[2] - r[0]).toLong() * max(0, r[3] - r[1])
}
