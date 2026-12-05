package app.filterspike

import android.graphics.Rect
import android.graphics.RectF
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** A rectangle to cover on screen, with the detection that caused it (for debug labels). */
/**
 * [reason]: debug text (scores). [why]: what the model saw, in the user's words (cover caption,
 * skip notice); [score]: the score that triggered it, 0 if none. [blur]: heavily blurred pixels
 * of the covered area (see [Blur]); null draws an opaque cover.
 */
data class CoverRect(
    val rect: Rect, val reason: String, val blur: android.graphics.Bitmap? = null,
    val why: String = "", val score: Float = 0f,
)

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

    /**
     * An explicit detection with nothing around it (no torso part, no face of the matching
     * gender) is usually an object: food, fingers, furniture. It must pass this instead of
     * its normal low threshold. Found on Instagram: a brown elongated object at 0.64/0.77.
     */
    private const val UNSUPPORTED_EXPLICIT_THRESHOLD = 0.80f
    private const val SUPPORT_REACH = 1.0f
    private const val SUPPORT_MIN_SCORE = 0.35f
    private val torso = setOf(
        Label.FEMALE_BREAST_EXPOSED, Label.FEMALE_BREAST_COVERED, Label.MALE_BREAST_EXPOSED,
        Label.BELLY_EXPOSED, Label.BELLY_COVERED, Label.BUTTOCKS_EXPOSED, Label.BUTTOCKS_COVERED,
        Label.FEMALE_GENITALIA_EXPOSED, Label.FEMALE_GENITALIA_COVERED, Label.MALE_GENITALIA_EXPOSED,
        Label.ANUS_EXPOSED, Label.ANUS_COVERED,
    )

    /** Weak detections are trusted once the same photo has a confident one. */
    private const val CONTEXT_THRESHOLD = 0.20f
    /** Female faces that pull in an estimated body area in a "confirmed" photo. */
    private const val CONTEXT_FACE_THRESHOLD = 0.50f
    /** Context reaches this many box-sizes from an already confirmed box (chained). */
    private const val CONTEXT_REACH = 2.0f

    /**
     * Per-box decision, plus photo context: inside a photo region that already has a
     * confident detection, weaker detections of the same kinds are kept too, and (balanced
     * level) each confident female face adds the body area below it. Group photos are the
     * motivating case: NudeNet is confident about one person and unsure about the rest.
     * Context never crosses photo regions, and inside a region it only spreads to neighbours
     * of confirmed boxes (so adjacent thumbnails merged into one region don't infect each other).
     */
    fun decide(
        dets: List<Detection>, level: Level, minSidePx: Float, regions: List<Rect> = emptyList(),
    ): List<Detection> {
        val faces = dets.filter { it.label == Label.FACE_MALE || it.label == Label.FACE_FEMALE }
        fun thresholdFor(label: Label): Float? =
            explicit[label] ?: (if (level == Level.BALANCED) revealing[label] else null)
        fun supported(d: Detection): Boolean {
            val reach = SUPPORT_REACH * max(d.box.width(), d.box.height())
            return dets.any { o ->
                if (o === d || gap(d.box, o.box) > reach) return@any false
                when (o.label) {
                    Label.FACE_MALE -> d.label == Label.MALE_GENITALIA_EXPOSED || d.label == Label.BUTTOCKS_EXPOSED || d.label == Label.ANUS_EXPOSED
                    Label.FACE_FEMALE -> d.label != Label.MALE_GENITALIA_EXPOSED
                    in torso -> o.score >= SUPPORT_MIN_SCORE
                    else -> false
                }
            }
        }
        fun passes(d: Detection, thr: Float): Boolean {
            val need = if (d.label in explicit && !supported(d)) max(thr, UNSUPPORTED_EXPLICIT_THRESHOLD) else thr
            if (d.score < need) return false
            if (d.box.width() < minSidePx && d.box.height() < minSidePx) return false
            // Local male context: an exposed belly next to a male face (and no female face
            // nearby) is a man. Checked only around this box, never for the whole tile.
            if (d.label == Label.BELLY_EXPOSED && nearestFace(d.box, faces) == Label.FACE_MALE) return false
            return true
        }

        val kept = dets.filter { d -> thresholdFor(d.label)?.let { passes(d, it) } ?: false }.toMutableList()

        for (region in regions) {
            fun inRegion(d: Detection) = region.contains(d.box.centerX().toInt(), d.box.centerY().toInt())
            // Seeds: detections that passed on their own in this photo region.
            val confirmed = kept.filter(::inRegion).toMutableList()
            if (confirmed.isEmpty()) continue
            // Candidates: weaker detections of covered kinds, and confident female faces.
            val candidates = dets.filter { d ->
                d !in kept && inRegion(d) && (
                    (thresholdFor(d.label) != null && passes(d, CONTEXT_THRESHOLD)) ||
                        (level == Level.BALANCED && d.label == Label.FACE_FEMALE && d.score >= CONTEXT_FACE_THRESHOLD)
                    )
            }.toMutableList()
            // Context spreads as a chain, only to things near something already confirmed:
            // neighbours in a group photo are reached, separate thumbnails far apart are not.
            var i = 0
            while (i < confirmed.size && candidates.isNotEmpty()) {
                val c = confirmed[i++]
                val reach = CONTEXT_REACH * max(c.box.width(), c.box.height())
                val it = candidates.iterator()
                while (it.hasNext()) {
                    val d = it.next()
                    if (gap(c.box, d.box) > reach) continue
                    it.remove()
                    confirmed += d                              // chains from the face/box itself
                    if (d.label == Label.FACE_FEMALE) {
                        // NudeNet sometimes calls a man's face female; if it also called this face
                        // male, don't guess a body for it.
                        val alsoMale = faces.any { it.label == Label.FACE_MALE && it.score >= 0.3f && Detector.iou(it.box, d.box) > 0.3f }
                        if (!alsoMale) bodyFromFace(d, region)?.let { kept += it }
                    } else kept += d
                }
            }
        }
        return kept
    }

    /** Body area below a female face: 3.2x face width, down to 7x face height, inside [region]. */
    private fun bodyFromFace(f: Detection, region: Rect): Detection? {
        val b = f.box
        val body = RectF(b.centerX() - 1.6f * b.width(), b.bottom, b.centerX() + 1.6f * b.width(), b.top + 7f * b.height())
        if (!body.intersect(RectF(region))) return null
        return Detection(Label.FACE_FEMALE, f.score, body, synthetic = true)
    }

    /** Edge-to-edge distance between two boxes (0 when they overlap). */
    private fun gap(a: RectF, b: RectF): Float {
        val dx = max(0f, max(a.left, b.left) - min(a.right, b.right))
        val dy = max(0f, max(a.top, b.top) - min(a.bottom, b.bottom))
        return hypot(dx, dy)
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
            // Estimated body areas are already generous; don't pad them again.
            val padW = if (d.synthetic) 1f else 1.40f
            val padH = if (d.synthetic) 1f else 1.45f
            val w = max(b.width() * padW, minSizePx.toFloat())
            val h = max(b.height() * padH, minSizePx.toFloat())
            val r = Rect(
                (b.centerX() - w / 2).roundToInt(), (b.centerY() - h / 2).roundToInt(),
                (b.centerX() + w / 2).roundToInt(), (b.centerY() + h / 2).roundToInt()
            )
            val name = if (d.synthetic) "body from face" else d.label.name.lowercase()
            CoverRect(r, "$name ${(d.score * 100).roundToInt()}%")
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
