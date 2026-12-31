package app.filterspike

import android.graphics.Rect

/**
 * A rectangle to cover on screen. [reason]: debug text (scores). [why]: what the model saw, in the user's words (cover caption,
 * skip notice); [score]: the score that triggered it, 0 if none. [skin]: how it looks, made from its frame
 * ([CoverLook]); null draws a flat cover. [revealable]: the user may uncover it (tap to
 * reveal, spec 2.3.4); false for regions not classified yet. [sure]: sure nudity, revealed only by a long press.
 * [clear]: the scores pass the thresholds by a margin; false = borderline, a new cover waits for a second look ([CoverHold]).
 */
data class CoverRect(
    val rect: Rect, val reason: String, val skin: CoverSkin? = null,
    val why: String = "", val score: Float = 0f,
    val revealable: Boolean = true, val sure: Boolean = false, val clear: Boolean = true,
    /** The photo was cut by the screen's edge there when it was covered ([OwnCovers]). */
    val openTop: Boolean = false, val openBottom: Boolean = false,
    /** What the photo looks like, to know it again after the user opened it ([RevealedPhotos]). */
    val print: RevealedPhotos.Print? = null,
    /** A photo of the screen that a menu or a dialog opened over: it stands still, whatever scrolls in the new window ([Behind]). */
    val behind: Boolean = false,
    /** The very scores it was covered for ([Freed]). */
    val judged: Modesty.Scores? = null,
)
