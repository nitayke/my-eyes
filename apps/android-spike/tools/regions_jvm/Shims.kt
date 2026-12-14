// JVM stand-ins for android.graphics (tools/photo_regions.py only; never part of the app).
package android.graphics

class Rect(@JvmField var left: Int = 0, @JvmField var top: Int = 0, @JvmField var right: Int = 0, @JvmField var bottom: Int = 0) {
    fun width() = right - left
    fun height() = bottom - top
    override fun toString() = "$left $top $right $bottom"
}

class Bitmap(val width: Int, val height: Int, val px: IntArray) {
    enum class Config { ARGB_8888 }
    val config = Config.ARGB_8888
    val rowBytes get() = width * 4
    val generationId = 0

    /** Like Android: R, G, B, A bytes per pixel, row after row (an IntBuffer gets them as little-endian ints). */
    fun copyPixelsToBuffer(dst: java.nio.Buffer) {
        if (dst is java.nio.IntBuffer) {
            for (p in px) dst.put((p and 0xFF00FF00.toInt()) or ((p and 0xFF) shl 16) or ((p shr 16) and 0xFF))
            return
        }
        val b = dst as java.nio.ByteBuffer
        for (p in px) { b.put((p shr 16).toByte()); b.put((p shr 8).toByte()); b.put(p.toByte()); b.put((p ushr 24).toByte()) }
    }

    fun getPixels(pixels: IntArray, offset: Int, stride: Int, x: Int, y: Int, w: Int, h: Int) {
        require(x >= 0 && y >= 0 && x + w <= width && y + h <= height) { "out of bounds $x $y $w $h" }
        for (j in 0 until h) for (i in 0 until w) pixels[offset + j * stride + i] = px[(y + j) * width + x + i]
    }
}
