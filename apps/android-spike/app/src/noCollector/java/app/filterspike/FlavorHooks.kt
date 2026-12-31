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
                level: Int, nudeGate: Float) {}

    /** True when the hooks below want each scan's covers (the developer build's cover log); false here: nothing is built or kept. */
    const val wantsCovers = false

    @Suppress("UNUSED_PARAMETER")
    fun coverPixels(service: FilterService, bmp: Bitmap, windowOffset: Rect, scan: CoverScan): Any? = null
    @Suppress("UNUSED_PARAMETER")
    fun onCovers(service: FilterService, scan: CoverScan, pixels: Any?, shown: List<IntArray>, waiting: List<IntArray>) {}
    @Suppress("UNUSED_PARAMETER")
    fun onScanDiscarded(service: FilterService, scan: CoverScan) {}
    @Suppress("UNUSED_PARAMETER")
    fun onCoversReleased(why: String) {}
    fun onCoversCleared() {}

    const val wantsDump = false

    @Suppress("UNUSED_PARAMETER")
    fun beginDump(service: android.content.Context, bmp: Bitmap): Any? = null

    @Suppress("UNUSED_PARAMETER")
    fun finishDump(
        dump: Any?, scanPkg: String, off: Rect, local: Rect, finder: String,
        cellMask: BooleanArray?, cellMapThr: Float?, screenRegions: List<Rect>,
        tiles: List<Rect>, modScores: List<Pair<Rect, Modesty.Scores>>, rects: List<CoverRect>,
    ) {}

    fun onHomeCreate(activity: Activity, column: ViewGroup) {}
    fun onHomeResume(activity: Activity) {}
}
