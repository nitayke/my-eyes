package app.filterspike

import kotlin.math.max

/**
 * Which of the images in WhatsApp's accessibility tree are photos to judge. In a chat, a chat list or a gallery only those inside the list: outside it are the wallpaper and the buttons.
 * Until 27 Dec 2026 any list on the screen meant that, also a strip of thumbnails next to an opened photo: the photo itself was dropped and never judged (the likely cause of a miss the user reported).
 */
object WhatsAppPhotos {
    class Found(val box: IntArray, val inList: Boolean)

    /** From this share of the screen a list is the screen's content, not a strip in a viewer. */
    private const val MAIN_LIST = 0.5f

    /**
     * [hasInput]: there is a text field, so it is a chat even when the keyboard leaves its list only a small part of the screen.
     * Null = the tree does not say where the photos are: the photo map is asked.
     */
    fun pick(found: List<Found>, lists: List<IntArray>, screen: IntArray, hasInput: Boolean, viewerMinPx: Int): List<IntArray>? {
        val listScreen = lists.isNotEmpty() && (hasInput || lists.any { area(it) >= MAIN_LIST * area(screen) })
        if (!listScreen) {
            return found.map { it.box }.filter { it[2] - it[0] >= viewerMinPx && it[3] - it[1] >= viewerMinPx }.ifEmpty { null }
        }
        val inside = found.filter { it.inList }.map { it.box }
        // A pager is a list too, and its photo is not always an image view.
        if (inside.isEmpty() && !hasInput) return null
        return inside.filter { a -> inside.none { b -> b !== a && !b.contentEquals(a) && contains(b, a) } }
    }

    private fun contains(b: IntArray, a: IntArray) = b[0] <= a[0] && b[1] <= a[1] && b[2] >= a[2] && b[3] >= a[3]

    private fun area(r: IntArray) = max(0, r[2] - r[0]).toLong() * max(0, r[3] - r[1])
}
