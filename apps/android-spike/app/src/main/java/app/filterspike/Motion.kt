package app.filterspike

import android.animation.ValueAnimator

/** Whether the phone's animations are on (Settings > Developer options / accessibility "remove animations"). */
object Motion {
    val enabled: Boolean get() = ValueAnimator.areAnimatorsEnabled()
}
