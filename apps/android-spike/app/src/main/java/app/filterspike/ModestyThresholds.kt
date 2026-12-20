package app.filterspike

import android.content.Context
import android.util.Log
import org.json.JSONObject

/**
 * Cover thresholds for one exposure-classifier model. They belong to the model, not to the app:
 * ml/calibrate.py --write puts them in a sidecar next to the model (assets/modesty_320.json), so a
 * new model never runs silently with the previous model's thresholds. Missing file or key: the
 * defaults below (v1 student, recall first: reveal 0.4 caught 12/12 revealing feed regions).
 * Each threshold is set by the cost of a miss (docs/labeling-guide.md section 7): strict for nudity,
 * every woman (level 4) and strongly revealing; looser for bare shoulders only, level 3 and men.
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
) {
    companion object {
        const val SIDECAR = "modesty_320.json"

        /**
         * The sidecar's thresholds for every [Sensitivity]. BALANCED is "thresholds"; the others are "presets"
         * (ml/calibrate.py --presets), clamped here too: STRICT never looser than BALANCED, RELAXED never stricter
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
            fun preset(key: String) = parse(presets.optJSONObject(key) ?: JSONObject(), base)
            val strict = preset("strict").let { s ->
                ModestyThresholds(
                    reveal = minOf(s.reveal, base.reveal), casualAtL2 = minOf(s.casualAtL2, base.casualAtL2),
                    casual = minOf(s.casual, base.casual), woman = minOf(s.woman, base.woman),
                    man = minOf(s.man, base.man), nude = minOf(s.nude, base.nude), strong = minOf(s.strong, base.strong),
                    nudeSure = base.nudeSure, nudePerson = base.nudePerson,
                )
            }
            val relaxed = preset("relaxed").let { r ->
                ModestyThresholds(
                    reveal = maxOf(r.reveal, base.reveal), casualAtL2 = maxOf(r.casualAtL2, base.casualAtL2),
                    casual = maxOf(r.casual, base.casual), woman = maxOf(r.woman, base.woman),
                    man = maxOf(r.man, base.man), nude = maxOf(r.nude, base.nude), strong = maxOf(r.strong, base.strong),
                    nudeSure = base.nudeSure, nudePerson = base.nudePerson,
                )
            }
            Log.i("FilterSpike", "thresholds: balanced $base, strict $strict, relaxed $relaxed")
            return mapOf(Sensitivity.STRICT to strict, Sensitivity.BALANCED to base, Sensitivity.RELAXED to relaxed)
        }

        private fun parse(j: JSONObject, d: ModestyThresholds): ModestyThresholds {
            fun f(k: String, def: Float) = j.optDouble(k, def.toDouble()).toFloat()
            return ModestyThresholds(
                reveal = f("t_reveal", d.reveal), casualAtL2 = f("t_casual_at_l2", d.casualAtL2),
                casual = f("t_casual", d.casual), woman = f("t_woman", d.woman),
                man = f("t_manpart", d.man), nude = f("t_nude", d.nude), strong = f("t_strong", d.strong),
                nudeSure = f("t_nude_sure", d.nudeSure), nudePerson = f("t_nude_person", d.nudePerson),
            )
        }
    }
}
