// Runs the app's own PhotoRegions.find() on the PC JVM (android.graphics stand-ins in Shims.kt).
// Driven by tools/photo_regions.py, the only way PC scripts get regions: there is no Python copy of the logic.
package app.filterspike

import android.graphics.Bitmap
import android.graphics.Rect
import java.io.File

/** A <name>.rgb file: big-endian u16 width, u16 height, then RGB bytes. */
private fun readRgb(f: File): Bitmap {
    val b = f.readBytes()
    val w = ((b[0].toInt() and 0xFF) shl 8) or (b[1].toInt() and 0xFF)
    val h = ((b[2].toInt() and 0xFF) shl 8) or (b[3].toInt() and 0xFF)
    val px = IntArray(w * h) { i ->
        val o = 4 + i * 3
        (0xFF shl 24) or ((b[o].toInt() and 0xFF) shl 16) or ((b[o + 1].toInt() and 0xFF) shl 8) or (b[o + 2].toInt() and 0xFF)
    }
    return Bitmap(w, h, px)
}

/** PR_TUNE="minNeighbours=2,tighten=1,tightenPad=0,minFill=35,solidCells=3": PhotoRegions.ModelTune for PC benches. */
private fun applyTune() {
    val env = System.getenv("PR_TUNE")?.takeIf { it.isNotBlank() } ?: return
    val kv = env.split(",").associate { it.substringBefore("=").trim() to it.substringAfter("=").trim() }
    val d = PhotoRegions.ModelTune()
    PhotoRegions.tune = PhotoRegions.ModelTune(
        minNeighbours = kv["minNeighbours"]?.toInt() ?: d.minNeighbours,
        tighten = kv["tighten"]?.let { it == "1" || it == "true" } ?: d.tighten,
        tightenPad = kv["tightenPad"]?.toInt() ?: d.tightenPad,
        minFill = kv["minFill"]?.toInt() ?: d.minFill,
        solidCells = kv["solidCells"]?.toInt() ?: d.solidCells)
    System.err.println("PhotoRegions tune: ${PhotoRegions.tune}")
}

fun main(args: Array<String>) {
    applyTune()
    if (args.isEmpty() || args[0] == "--serve") {
        // One request per stdin line: "<file.rgb> <left> <top> <right> <bottom>" (the content rect), optionally
        // prefixed "MASK <file.mask> " (one byte per content cell, row-major, nonzero = photo cell; see cellMask), or
        // "MASKU <file.mask> " for the union of the mask and the colour rules.
        // One reply per line: "l t r b;l t r b;..." (empty line = no region), or "ERR <message>".
        val out = System.out.bufferedWriter()
        while (true) {
            val line = readLine() ?: break
            if (line.isBlank()) continue
            val reply = runCatching {
                var p = line.trim().split(" ")
                var mask: BooleanArray? = null
                val union = p[0] == "MASKU"
                if (p[0] == "MASK" || union) {
                    mask = File(p[1]).readBytes().let { b -> BooleanArray(b.size) { b[it].toInt() != 0 } }
                    p = p.drop(2)
                }
                val n = p.size
                val c = Rect(p[n - 4].toInt(), p[n - 3].toInt(), p[n - 2].toInt(), p[n - 1].toInt())
                PhotoRegions.find(readRgb(File(p.subList(0, n - 4).joinToString(" "))), c, mask, union).joinToString(";")
            }.getOrElse { "ERR " + (it.message ?: it.toString()).replace('\n', ' ') }
            out.write(reply); out.newLine(); out.flush()
        }
        return
    }
    // Batch timing mode: args[0] = dir of .rgb files; prints "name|regions|ms" (whole image as content).
    for (f in File(args[0]).listFiles()!!.filter { it.name.endsWith(".rgb") }.sortedBy { it.name }) {
        val bmp = readRgb(f)
        val c = Rect(0, 0, bmp.width, bmp.height)
        var regs = PhotoRegions.find(bmp, c)
        val t = System.nanoTime()
        repeat(5) { regs = PhotoRegions.find(bmp, c) }
        println(f.name.removeSuffix(".rgb") + "|" + regs.joinToString(";") + "|" + "%.2f".format((System.nanoTime() - t) / 5e6))
    }
}
