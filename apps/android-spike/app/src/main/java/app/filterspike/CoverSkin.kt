package app.filterspike

import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Shader

/**
 * A [CoverLook] as the overlay draws it: one small texture per surface, stretched over the photo by the GPU in a single pass. Made when it is first drawn, so the scans in between, whose
 * covers keep the look they have, cost nothing here. Main thread, except the constructor.
 */
class CoverSkin(val look: CoverLook) {
    private class Made(val paint: Paint) { var w = 0; var h = 0 }
    private val made = arrayOfNulls<Made>(2)
    private val fit = Matrix()

    /** Paint for a photo of [width] x [height] whose upper left corner is at 0,0. [field]: the soft clouds instead of the plain surface. Beyond the photo the edge goes on. */
    fun paint(field: Boolean, width: Int, height: Int): Paint {
        val i = if (field) 1 else 0
        val m = made[i] ?: Made(Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG).apply {
            val px = if (field) look.field else look.plate
            shader = BitmapShader(Bitmap.createBitmap(px, look.w, look.h, Bitmap.Config.ARGB_8888), Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
        }).also { made[i] = it }
        if (m.w != width || m.h != height) {
            m.w = width; m.h = height
            fit.setScale(width / look.w.toFloat(), height / look.h.toFloat())
            m.paint.shader.setLocalMatrix(fit)
        }
        return m.paint
    }
}
