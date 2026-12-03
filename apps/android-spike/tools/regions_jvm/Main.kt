// Parity harness: runs PhotoRegions.find() on the JVM (tools/regions_parity.py).
package app.filterspike

import android.graphics.Bitmap
import android.graphics.Rect
import java.io.File

object Detector { const val SIZE = 320f }

fun main(args: Array<String>) {
    // args: dir with <name>.rgb (w h header ints, then RGB bytes); prints "name: l t r b; ..." and ms
    for (f in File(args[0]).listFiles()!!.filter { it.name.endsWith(".rgb") }.sortedBy { it.name }) {
        val b = f.readBytes()
        val w = ((b[0].toInt() and 0xFF) shl 8) or (b[1].toInt() and 0xFF)
        val h = ((b[2].toInt() and 0xFF) shl 8) or (b[3].toInt() and 0xFF)
        val px = IntArray(w * h) { i ->
            val o = 4 + i * 3
            (0xFF shl 24) or ((b[o].toInt() and 0xFF) shl 16) or ((b[o + 1].toInt() and 0xFF) shl 8) or (b[o + 2].toInt() and 0xFF)
        }
        val bmp = Bitmap(w, h, px)
        var regs = PhotoRegions.find(bmp, Rect(0, 0, w, h))
        val t = System.nanoTime()
        repeat(5) { regs = PhotoRegions.find(bmp, Rect(0, 0, w, h)) }
        val ms = (System.nanoTime() - t) / 5e6
        println(f.name.removeSuffix(".rgb") + "|" + regs.joinToString(";") + "|" + "%.2f".format(ms))
    }
}
