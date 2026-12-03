// JVM stand-ins for android.graphics (tools/regions_parity.py only; never part of the app).
package android.graphics

class Rect(@JvmField var left: Int = 0, @JvmField var top: Int = 0, @JvmField var right: Int = 0, @JvmField var bottom: Int = 0) {
    fun width() = right - left
    fun height() = bottom - top
    override fun toString() = "$left $top $right $bottom"
}

class Bitmap(val width: Int, val height: Int, val px: IntArray) {
    fun getPixels(pixels: IntArray, offset: Int, stride: Int, x: Int, y: Int, w: Int, h: Int) {
        require(x >= 0 && y >= 0 && x + w <= width && y + h <= height) { "out of bounds $x $y $w $h" }
        for (j in 0 until h) for (i in 0 until w) pixels[offset + j * stride + i] = px[(y + j) * width + x + i]
    }
}
