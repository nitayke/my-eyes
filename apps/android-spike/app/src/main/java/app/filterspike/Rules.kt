package app.filterspike

import android.graphics.Rect
import android.graphics.RectF
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.roundToInt

/** A rectangle to cover on screen, with the detection that caused it (for debug labels). */
data class CoverRect(val rect: Rect, val reason: String)

/**
 * Stage-A decision layer from the spec (3.3.6, 3.3.7): per-box thresholds, a local male
 * context check, padding, a minimum size, clipping and merging. Thresholds are first guesses
 * for the spike and should be tuned on the golden set later.
 */
object Rules {

    /** Always covered (recall first: low thresholds). */
    private val explicit = mapOf(
        Label.FEMALE_GENITALIA_EXPOSED to 0.30f,
        Label.MALE_GENITALIA_EXPOSED to 0.30f,
        Label.FEMALE_BREAST_EXPOSED to 0.30f,
        Label.ANUS_EXPOSED to 0.30f,
        Label.BUTTOCKS_EXPOSED to 0.35f,
    )

    /** Added at the balanced level (precision first: higher thresholds). */
    private val revealing = mapOf(
        Label.FEMALE_BREAST_COVERED to 0.45f,
        Label.FEMALE_GENITALIA_COVERED to 0.45f,
        Label.BUTTOCKS_COVERED to 0.50f,
        Label.BELLY_EXPOSED to 0.45f,
    )

    fun decide(dets: List<Detection>, level: Level, minSidePx: Float): List<Detection> {
        val faces = dets.filter { it.label == Label.FACE_MALE || it.label == Label.FACE_FEMALE }
        return dets.filter { d ->
            val thr = explicit[d.label]
                ?: (if (level == Level.BALANCED) revealing[d.label] else null)
                ?: return@filter false
            if (d.score < thr) return@filter false
            if (d.box.width() < minSidePx && d.box.height() < minSidePx) return@filter false
            // Local male context: an exposed belly next to a male face (and no female face
            // nearby) is a man. Checked only around this box, never for the whole tile.
            if (d.label == Label.BELLY_EXPOSED && nearestFace(d.box, faces) == Label.FACE_MALE) {
                return@filter false
            }
            true
        }
    }

    private fun nearestFace(box: RectF, faces: List<Detection>): Label? {
        val reach = 2.5f * max(box.width(), box.height())
        return faces
            .map { it to hypot(it.box.centerX() - box.centerX(), it.box.centerY() - box.centerY()) }
            .filter { it.second <= reach }
            .minByOrNull { it.second }
            ?.first?.label
    }

    /**
     * Pads each box (40% wider, 45% taller), enforces a minimum size around the centre,
     * clips to [content] and merges boxes that overlap or are closer than [gapPx].
     */
    fun toCoverRects(dets: List<Detection>, content: Rect, minSizePx: Int, gapPx: Int): List<CoverRect> {
        var rects = dets.map { d ->
            val b = d.box
            val w = max(b.width() * 1.40f, minSizePx.toFloat())
            val h = max(b.height() * 1.45f, minSizePx.toFloat())
            val r = Rect(
                (b.centerX() - w / 2).roundToInt(), (b.centerY() - h / 2).roundToInt(),
                (b.centerX() + w / 2).roundToInt(), (b.centerY() + h / 2).roundToInt()
            )
            CoverRect(r, "${d.label.name.lowercase()} ${(d.score * 100).roundToInt()}%")
        }.mapNotNull { c -> if (c.rect.intersect(content)) c else null }

        var merged = true
        while (merged) {
            merged = false
            val out = ArrayList<CoverRect>()
            for (c in rects) {
                val near = out.indexOfFirst { o ->
                    Rect(o.rect).apply { inset(-gapPx, -gapPx) }.let { Rect.intersects(it, c.rect) }
                }
                if (near >= 0) {
                    val o = out[near]
                    out[near] = CoverRect(Rect(o.rect).apply { union(c.rect) }, o.reason + "\n" + c.reason)
                    merged = true
                } else out += c
            }
            rects = out
        }
        return rects
    }
}
