package app.filterspike

import android.app.Activity
import android.graphics.Bitmap
import android.graphics.Rect
import android.view.ViewGroup

/**
 * No-op hooks for the spike and play flavors. The collector flavor (src/collector) has the real ones: error
 * reports with images (spec 6.2.7). Keeping that code out of this source set means it is never compiled into
 * the Play build.
 */
object FlavorHooks {
    /** True when [onFrame] wants the scanned frames; false here, so the scan builds nothing for it. */
    const val wantsFrames = false

    /** Scans are paused while a report screen is open (collector only). */
    val scanPaused: Boolean get() = false

    fun onServiceStarted(service: FilterService) {}
    fun onServiceStopped(service: FilterService) {}

    @Suppress("UNUSED_PARAMETER")
    fun onFrame(service: FilterService, bmp: Bitmap, windowOffset: Rect, pkg: String, regions: List<FrameRegion>,
                level: Int, blockMen: Boolean, nudeGate: Float) {}

    fun onHomeCreate(activity: Activity, column: ViewGroup) {}
    fun onHomeResume(activity: Activity) {}
}
