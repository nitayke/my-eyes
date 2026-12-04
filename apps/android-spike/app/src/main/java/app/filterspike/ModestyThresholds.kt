package app.filterspike

import android.content.Context
import android.util.Log
import org.json.JSONObject

/**
 * Cover thresholds for one exposure-classifier model. They belong to the model, not to the app:
 * ml/calibrate.py --write puts them in a sidecar next to the model (assets/modesty_320.json), so a
 * new model never runs silently with the previous model's thresholds. Missing file or key: the
 * defaults below (v1 student, recall first: reveal 0.4 caught 12/12 revealing feed regions).
 */
data class ModestyThresholds(
    val reveal: Float = 0.4f,
    val casualAtL2: Float = 0.7f,   // level 2 also covers confident level-3 scores (2-vs-3 confusion is OK)
    val casual: Float = 0.5f,
    val woman: Float = 0.6f,
    val man: Float = 0.9f,
    val nude: Float = 0.3f,
) {
    companion object {
        const val SIDECAR = "modesty_320.json"

        fun load(context: Context): ModestyThresholds {
            val text = runCatching { context.assets.open(SIDECAR).bufferedReader().use { it.readText() } }
                .getOrNull() ?: return ModestyThresholds().also { Log.w("FilterSpike", "no $SIDECAR: default thresholds") }
            val j = JSONObject(text).optJSONObject("thresholds") ?: JSONObject()
            val d = ModestyThresholds()
            fun f(k: String, def: Float) = j.optDouble(k, def.toDouble()).toFloat()
            return ModestyThresholds(
                reveal = f("t_reveal", d.reveal), casualAtL2 = f("t_casual_at_l2", d.casualAtL2),
                casual = f("t_casual", d.casual), woman = f("t_woman", d.woman),
                man = f("t_manpart", d.man), nude = f("t_nude", d.nude),
            )
        }
    }
}
