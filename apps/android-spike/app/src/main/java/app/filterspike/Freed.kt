package app.filterspike

/**
 * Covers that the face check took back ([SmallChild]), by the scores they were made for (31 Dec 2026). Where the screenshot leaves our covers out, the next
 * scan sees the photo and its new scores, and that is enough. On Android 11-13 it sees the cover, and a photo under a cover is never judged again
 * ([OwnCovers]): there the cover is taken off at once, and a scan that began before must not bring it back.
 * By identity, so another photo with equal scores keeps its cover. Pure, for JVM tests. Main thread only.
 */
class Freed(private val capacity: Int = 16) {
    private val last = ArrayDeque<Modesty.Scores>()

    fun add(s: Modesty.Scores) { last.addFirst(s); while (last.size > capacity) last.removeLast() }

    /** [items] without those whose cover was taken back. */
    fun <T> without(items: List<T>, judged: (T) -> Modesty.Scores?): List<T> =
        if (last.isEmpty()) items else items.filterNot { i -> judged(i).let { j -> j != null && last.any { it === j } } }
}
