package app.filterspike

/**
 * How far a row of photos (a carousel, a shelf, a page of tabs) has moved sideways, from its scroll events (29 Dec 2026). The same idea as [ScrollTracker] and its [path], with two differences:
 * only the photos inside the row move, so its bounds must be asked for once a gesture ([Heard.NEW]), and a swipe between tabs scrolls the strip of their names too, so one scroller is followed at a time.
 *
 * Pure (no android.*) so it runs in JVM unit tests. Main thread only. Times: uptimeMillis.
 */
class SideScroll {
    enum class Heard {
        /** The first event of a scroller that is followed from now on: where is it on the screen? */
        NEW,
        SAME,
        /** Another scroller of this gesture. */
        OTHER,
    }

    /** Cumulative offset in px, grows when content moves left. */
    var x = 0f; private set
    /** [x] before the motion of the last [Heard.NEW]. */
    var before = 0f; private set
    /** Tells an answer about an earlier gesture from one about this. */
    var gesture = 0; private set
    val path = ScrollPath()
    private var key: String? = null
    private var lastAt = Double.NEGATIVE_INFINITY
    private val empty = HashSet<String>()
    /** What scrollers that are not followed have moved in this gesture. */
    private val missed = HashMap<String, Int>()

    fun moved(scroller: String, dx: Int, sentAt: Double): Heard {
        if (sentAt - lastAt > ScrollPath.NEXT_MS) reset()
        lastAt = maxOf(lastAt, sentAt)
        val new = key == null && scroller !in empty
        if (!new && scroller != key) { missed.merge(scroller, dx, Int::plus); return Heard.OTHER }
        val move = dx + (missed.remove(scroller) ?: 0)
        if (new) { key = scroller; before = x; gesture++ }
        x += move
        path.moved(x, move.toFloat(), sentAt)
        return if (new) Heard.NEW else Heard.SAME
    }

    /** No cover lies in the scroller that is followed: another one of this gesture may have them. */
    fun nothingThere() { key?.let { empty += it }; key = null }

    /** The next event begins a new gesture. */
    fun reset() { key = null; empty.clear(); missed.clear(); lastAt = Double.NEGATIVE_INFINITY; gesture++ }
}
