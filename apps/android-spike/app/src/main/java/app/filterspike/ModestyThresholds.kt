package app.filterspike

import android.content.Context
import android.util.Log
import org.json.JSONObject

/** Why something is covered; the caption's text lives in strings.xml. */
enum class CoverKind { NUDE, REVEAL, CASUAL }

/**
 * Cover thresholds for one exposure-classifier model. They belong to the model, not to the app:
 * ml/calibrate_app.py --write puts them in a sidecar next to the model (assets/modesty_320.json), so a
 * new model never runs silently with the previous model's thresholds. Missing file or key: the
 * defaults below (v1 student, recall first: reveal 0.4 caught 12/12 revealing feed regions).
 * The rule itself is [coverKind]. Nudity has up to four thresholds (user's paid targets, 24 Dec 2026): 99.5% nudity
 * recall needs a very low one, and level 2 paid for it with needless covers although `strong` catches nudity there too.
 */
data class ModestyThresholds(
    val reveal: Float = 0.4f,
    val casualAtL2: Float = 0.7f,   // level 2 also covers confident level-3 scores (2-vs-3 confusion is OK)
    val casual: Float = 0.5f,
    val woman: Float = 0.6f,
    val man: Float = 0.9f,
    val nude: Float = 0.3f,
    /** Strongly revealing (6th output). Off (above any score) unless the sidecar has t_strong: models
     *  before v6 have no usable 6th output. */
    val strong: Float = 2f,
    /** Sure nudity (spec 2.3.4, 14 Dec 2026): covers at or above it skip tap-to-reveal, long press only.
     *  Measured per model with ml/nude_gate.py; 0.9 for v7. */
    val nudeSure: Float = 0.9f,
    /** Person gate on the nudity rule (user, 20 Dec 2026): t_nude covers only if max(t_woman, t_manpart) >= this, so
     *  maps, objects and drawings with a spurious nudity score stay uncovered. 0 = off (models without the key).
     *  f13 on the locked dev set: L1 recall 97.7 -> 97.4% (1 of 305), phone views of no-person images 6.4 -> 4.7%. */
    val nudePerson: Float = 0f,
    /** A picture counts as "a woman is there" from this t_woman up; below it nudity uses the *NoWoman thresholds. */
    val womanSeen: Float = 0f,
    /** Nudity at level 1 when no woman is seen (men, close-ups, spurious scores on objects). */
    val nudeNoWoman: Float = nude,
    /** Nudity at level 2 and up, with and without a woman there. */
    val nudeL2: Float = nude,
    val nudeNoWomanL2: Float = nudeNoWoman,
    /** `strong` for small regions (FilterService.SMALL_STRONG_DP; user, 19 Dec 2026). */
    val strongSmall: Float = strong,
    /**
     * A second view for close decisions (24 Dec 2026): this share of every side of the region is cut off, the model looks once more, and the mean of the two answers decides
     * ([isOpen], [Modesty.Scores.mean]). On the locked regions it takes away a third of level 2's needless covers at the same recall (ml/RESULTS.md). 0 = off.
     */
    val lookInset: Float = 0f,
    /** Close = the decision would change if the scores moved by this much (log-odds). */
    val lookMargin: Float = 1.5f,
    /** From this P(small child) up a picture is not covered ([isSmallChild]). Off (above any score) for models without that output. */
    val smallChild: Float = 2f,
) {
    /** The nudity part of the rule: enough nudity for this level, and (older models) a person in the picture. */
    fun nudeHit(level: Int, s: Modesty.Scores): Boolean {
        val seen = s.woman >= womanSeen
        val t = if (level >= 2) { if (seen) nudeL2 else nudeNoWomanL2 } else { if (seen) nude else nudeNoWoman }
        return s.nude >= t && maxOf(s.woman, s.manPartial) >= nudePerson
    }

    /** A small child is never covered, except for sure nudity (user, 30 Dec 2026). When the faces say it the limit is [FACE_NUDE_SURE]. */
    fun isSmallChild(s: Modesty.Scores): Boolean =
        s.child >= smallChild && s.nude < nudeSure || s.face >= FACE_CHILD && s.nude < FACE_NUDE_SURE

    /**
     * What the filter covers at a level (1 nudity, 2 revealing, 3 extended), or null. Men count only for nudity
     * (user, 23 Dec 2026). The first rule that fires is also what the user is told; the recall-first nudity threshold
     * fires on swimwear too, so below [NUDE_CAPTION_MIN] such a cover is called revealing (covering is unchanged).
     * [small] = the region is at most SMALL_STRONG_DP long.
     */
    fun coverKind(level: Int, s: Modesty.Scores, small: Boolean): Pair<CoverKind, Float>? {
        if (isSmallChild(s)) return null
        val nudeHit = nudeHit(level, s)
        return when {
            level >= 2 && nudeHit && s.nude < NUDE_CAPTION_MIN && (s.strong >= strong || s.reveal >= reveal) ->
                CoverKind.REVEAL to maxOf(s.strong, s.reveal)
            level >= 1 && nudeHit -> CoverKind.NUDE to s.nude
            // The woman gate keeps empty beaches and landscapes with a high `strong` uncovered.
            level >= 2 && s.woman >= STRONG_WOMAN_MIN && s.strong >= (if (small) maxOf(strong, strongSmall) else strong) ->
                CoverKind.REVEAL to s.strong
            level >= 3 && s.woman >= womanSeen && s.reveal >= reveal -> CoverKind.REVEAL to s.reveal
            level >= 3 && s.woman >= womanSeen && s.casual >= casual -> CoverKind.CASUAL to s.casual
            else -> null
        }
    }

    /** The same thresholds moved by [d] in log-odds; 0, 1 and above mean "off" and stay. */
    private fun moved(d: Float): ModestyThresholds {
        fun m(p: Float) = if (p <= 0f || p >= 1f) p else (1 / (1 + kotlin.math.exp(-(kotlin.math.ln(p / (1 - p)) + d))))
        return copy(reveal = m(reveal), casual = m(casual), nude = m(nude), strong = m(strong), nudeNoWoman = m(nudeNoWoman),
            nudeL2 = m(nudeL2), nudeNoWomanL2 = m(nudeNoWomanL2), strongSmall = m(strongSmall))
    }
    private val raised: ModestyThresholds by lazy { moved(CLEAR_MARGIN) }
    private val stricterLook: ModestyThresholds by lazy { moved(-lookMargin) }
    private val looserLook: ModestyThresholds by lazy { moved(lookMargin) }

    /** Too close to call from one view: covered with thresholds a bit lower, not covered with thresholds a bit higher. */
    fun isOpen(level: Int, s: Modesty.Scores, small: Boolean): Boolean =
        lookInset > 0f && stricterLook.coverKind(level, s, small) != null && looserLook.coverKind(level, s, small) == null

    /** The scores cover by a margin, not by a hair: such a cover needs no second look ([CoverHold]). */
    fun isClear(level: Int, s: Modesty.Scores, small: Boolean): Boolean = raised.coverKind(level, s, small) != null

    companion object {
        /**
         * Sure nudity for a photo whose every face is a small child's (user, 31 Dec 2026): the model gives a baby in a diaper .91 to .99, so [nudeSure] kept
         * them covered. With [FACE_CHILD] 2 of the 1,236 right covers of locked v13 come off (ml/RESULTS.md).
         */
        const val FACE_NUDE_SURE = 0.99f
        /** The age model's P(small child) that every face needs ([SmallChild]): 97% of faces aged 0-2, 60% of 3-9, 6% of 10-19, .1% of grown people (FairFace). */
        const val FACE_CHILD = 0.85f

        /**
         * How far (log-odds) above a threshold a score must be to cover on one look. Measured 24 Dec 2026 with f29f on 338 locked
         * phone regions and 8 simulated opening frames of each (dimmed, shrunk, cut, low resolution): 2 holds back 84-96% of the
         * covers that only such a frame gets, and 81% (level 2) / 91% (level 3) of the right covers still show at once.
         */
        const val CLEAR_MARGIN = 2f

        const val SIDECAR = "modesty_320.json"

        /** At level 2+, a nudity score below this is captioned "revealing" when that fires too. */
        const val NUDE_CAPTION_MIN = 0.5f

        /** `strong` counts only with at least this t_woman. */
        const val STRONG_WOMAN_MIN = 0.4f

        /**
         * The sidecar's thresholds for every [Sensitivity]. BALANCED is "thresholds"; the others are "presets"
         * (ml/calibrate_app.py), clamped here too: STRICT never looser than BALANCED, RELAXED never stricter
         * (since 16 Dec 2026 RELAXED also relaxes t_nude per spec 3.3.9.1; nudeSure stays at BALANCED).
         * A sidecar without presets gives BALANCED for all three.
         */
        fun load(context: Context): Map<Sensitivity, ModestyThresholds> {
            val text = runCatching { context.assets.open(SIDECAR).bufferedReader().use { it.readText() } }
                .getOrNull()
            if (text == null) {
                Log.w("FilterSpike", "no $SIDECAR: default thresholds")
                return Sensitivity.entries.associateWith { ModestyThresholds() }
            }
            val root = JSONObject(text)
            val base = parse(root.optJSONObject("thresholds") ?: JSONObject(), ModestyThresholds())
            val presets = root.optJSONObject("presets") ?: JSONObject()
            fun preset(key: String) = presets.optJSONObject(key)?.let { parse(it, base) } ?: base
            val strict = preset("strict").let { s ->
                ModestyThresholds(
                    reveal = minOf(s.reveal, base.reveal), casualAtL2 = minOf(s.casualAtL2, base.casualAtL2),
                    casual = minOf(s.casual, base.casual), woman = minOf(s.woman, base.woman),
                    man = minOf(s.man, base.man), nude = minOf(s.nude, base.nude), strong = minOf(s.strong, base.strong),
                    nudeSure = base.nudeSure, nudePerson = base.nudePerson, womanSeen = base.womanSeen,
                    nudeNoWoman = minOf(s.nudeNoWoman, base.nudeNoWoman), nudeL2 = minOf(s.nudeL2, base.nudeL2),
                    nudeNoWomanL2 = minOf(s.nudeNoWomanL2, base.nudeNoWomanL2), strongSmall = minOf(s.strongSmall, base.strongSmall),
                    lookInset = base.lookInset, lookMargin = base.lookMargin, smallChild = base.smallChild,
                )
            }
            val relaxed = preset("relaxed").let { r ->
                ModestyThresholds(
                    reveal = maxOf(r.reveal, base.reveal), casualAtL2 = maxOf(r.casualAtL2, base.casualAtL2),
                    casual = maxOf(r.casual, base.casual), woman = maxOf(r.woman, base.woman),
                    man = maxOf(r.man, base.man), nude = maxOf(r.nude, base.nude), strong = maxOf(r.strong, base.strong),
                    nudeSure = base.nudeSure, nudePerson = base.nudePerson, womanSeen = base.womanSeen,
                    nudeNoWoman = maxOf(r.nudeNoWoman, base.nudeNoWoman), nudeL2 = maxOf(r.nudeL2, base.nudeL2),
                    nudeNoWomanL2 = maxOf(r.nudeNoWomanL2, base.nudeNoWomanL2), strongSmall = maxOf(r.strongSmall, base.strongSmall),
                    lookInset = base.lookInset, lookMargin = base.lookMargin, smallChild = base.smallChild,
                )
            }
            Log.i("FilterSpike", "thresholds: balanced $base, strict $strict, relaxed $relaxed")
            return mapOf(Sensitivity.STRICT to strict, Sensitivity.BALANCED to base, Sensitivity.RELAXED to relaxed)
        }

        private fun parse(j: JSONObject, d: ModestyThresholds): ModestyThresholds {
            fun f(k: String, def: Float) = j.optDouble(k, def.toDouble()).toFloat()
            // A sidecar without the newer keys keeps one nudity threshold for everything, as its model was calibrated.
            val nude = f("t_nude", d.nude)
            val strong = f("t_strong", d.strong)
            return ModestyThresholds(
                reveal = f("t_reveal", d.reveal), casualAtL2 = f("t_casual_at_l2", d.casualAtL2),
                casual = f("t_casual", d.casual), woman = f("t_woman", d.woman),
                man = f("t_manpart", d.man), nude = nude, strong = strong,
                nudeSure = f("t_nude_sure", d.nudeSure), nudePerson = f("t_nude_person", d.nudePerson),
                womanSeen = f("t_woman_seen", d.womanSeen), nudeNoWoman = f("t_nude_no_woman", nude),
                nudeL2 = f("t_nude_l2", nude), nudeNoWomanL2 = f("t_nude_no_woman_l2", nude),
                strongSmall = f("t_strong_small", strong),
                lookInset = f("look_inset", d.lookInset), lookMargin = f("look_margin", d.lookMargin),
                smallChild = f("t_small_child", d.smallChild),
            )
        }
    }
}
