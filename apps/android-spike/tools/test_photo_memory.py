"""JVM test of the app's PhotoMemory.kt (no phone): which remembered scores come back on a later frame. ~20 s.

    ml/.venv/Scripts/python apps/android-spike/tools/test_photo_memory.py     (from the repo root)
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import photo_regions as p  # noqa: E402  (jar lookup)

SHIM = """package android.graphics
class Rect(@JvmField var left: Int = 0, @JvmField var top: Int = 0, @JvmField var right: Int = 0, @JvmField var bottom: Int = 0) {
    constructor(r: Rect) : this(r.left, r.top, r.right, r.bottom)
    fun width() = right - left
    fun height() = bottom - top
    fun intersect(o: Rect): Boolean {
        if (left >= o.right || o.left >= right || top >= o.bottom || o.top >= bottom) return false
        left = maxOf(left, o.left); top = maxOf(top, o.top); right = minOf(right, o.right); bottom = minOf(bottom, o.bottom)
        return true
    }
    override fun equals(other: Any?) = other is Rect && other.toString() == toString()
    override fun hashCode() = toString().hashCode()
    override fun toString() = "[$left,$top,$right,$bottom]"
}
class Bitmap(val width: Int, val height: Int)
"""
STUB = """package app.filterspike
object Modesty { data class Scores(val woman: Float, val casual: Float, val reveal: Float, val manPartial: Float, val nude: Float, val strong: Float = 0f) }
"""
MAIN = """package app.filterspike
import android.graphics.*
var failed = 0
fun check(name: String, ok: Boolean) { println((if (ok) "ok   " else "FAIL ") + name); if (!ok) failed++ }
/** A video frame: a still dark street with a person (luma [mid]) in the middle, the page scrolled by [dy]. */
fun frame(mid: Int, dy: Int = 0): IntArray {
    val a = IntArray(1080 * 2460)
    for (y in 0 until 2460) for (x in 0 until 1080) {
        val p = y + dy
        val v = if (p in 500..1900 && x in 200..900) mid + (x * 7 + p * 3) % 25 else 20 + (x / 40 + p / 60) % 8
        a[y * 1080 + x] = v or (v shl 8) or (v shl 16)
    }
    return a
}
fun main() {
    val bmp = Bitmap(1080, 2460)
    val pos = Modesty.Scores(.98f, .9f, .9f, 0f, 0f, .90f); val neg = Modesty.Scores(.98f, .27f, .15f, 0f, 0f, .07f)
    val whole = Rect(0, 104, 1080, 2280); val a = frame(150); val b = frame(40)
    val main = Rect(0, 366, 1080, 2142); val strip = Rect(0, 104, 1080, 350)
    var m = PhotoMemory(); m.put("x", bmp, a, whole, whole, whole, 0, pos)
    check("the same frame reuses its score", m.get("x", bmp, a, main, main, whole)?.scores == pos)
    check("a changed frame is classified again", m.get("x", bmp, b, main, main, whole) == null)
    check("a still strip does not bring back the old cover", m.get("x", bmp, b, strip, strip, whole) == null)
    m.put("x", bmp, b, main, main, whole, 0, neg)
    check("the new score replaces the old one for good", m.visible("x", bmp, a, whole, 0, 0, setOf(main)).isEmpty())
    // Unchanged on purpose: a still photo leaving the screen keeps its whole score (user, 7 Dec 2026).
    m = PhotoMemory(); m.put("x", bmp, a, whole, whole, whole, 0, pos)
    val c = frame(150, 1400); val slice = Rect(0, 104, 1080, 880); val page = Rect(0, 1504, 1080, 2280); val view = Rect(0, 1504, 1080, 3680)
    check("a slice of a photo that scrolls away keeps its score", m.get("x", bmp, c, slice, page, view)?.scores == pos)
    // A small region inside a large photo (a badge) does not evict the photo.
    m.put("x", bmp, a, Rect(100, 600, 400, 900), Rect(100, 600, 400, 900), whole, 0, neg)
    check("a small region does not evict the photo around it", m.get("x", bmp, a, main, main, whole)?.scores == pos)
    // An answer on a cut photo is not the answer for the whole photo (reports of 27 Dec 2026).
    val screen = Rect(0, 104, 1080, 2460); val all = Rect(0, 500, 1080, 1900)
    fun judged(then: Rect) = PhotoMemory().also { it.put("x", bmp, a, then, then, screen, 0, pos) }
    m = judged(Rect(0, 600, 1080, 1800))
    check("a photo that was still opening is classified again", m.get("x", bmp, a, all, all, screen) == null && m.getGrown("x", bmp, a, all, all, screen) == null)
    m = judged(Rect(150, 500, 1080, 1900))
    check("a photo that was swiped in is classified again", m.get("x", bmp, a, all, all, screen) == null && m.getGrown("x", bmp, a, all, all, screen) == null)
    m = judged(Rect(0, 510, 1080, 1890))
    check("the finder's edge moved a little: the answer stays", m.get("x", bmp, a, all, all, screen)?.scores == pos)
    val low = Rect(0, 104, 1080, 1700); val lower = Rect(0, 104, 1080, 1850)
    m = PhotoMemory(); m.put("x", bmp, a, Rect(0, 500, 1080, 1700), Rect(0, 500, 1080, 1700), low, 0, pos)
    check("a photo that is still entering keeps its answer", m.getGrown("x", bmp, a, Rect(0, 500, 1080, 1850), Rect(0, 500, 1080, 1850), lower)?.scores == pos)
    if (failed > 0) kotlin.system.exitProcess(1)
}
"""


def main():
    k = p.KOTLIN
    std = p._jar(f"org.jetbrains.kotlin/kotlin-stdlib/{k}/*/kotlin-stdlib-{k}.jar")
    cp = os.pathsep.join([
        p._jar(f"org.jetbrains.kotlin/kotlin-compiler-embeddable/{k}/*/*.jar"), std,
        p._jar(f"org.jetbrains.kotlin/kotlin-script-runtime/{k}/*/*.jar"), p._jar("org.jetbrains.kotlin/kotlin-reflect/*/*/*.jar"),
        p._jar(f"org.jetbrains.kotlin/kotlin-daemon-embeddable/{k}/*/*.jar"), p._jar("org.jetbrains.intellij.deps/trove4j/*/*/*.jar"),
        p._jar("org.jetbrains.kotlinx/kotlinx-coroutines-core-jvm/*/*/*.jar"), p._jar("org.jetbrains/annotations/13.0/*/*.jar")])
    with tempfile.TemporaryDirectory() as d:
        src = []
        for name, text in (("Shim", SHIM), ("Stub", STUB), ("Main", MAIN)):
            src.append(os.path.join(d, name + ".kt"))
            Path(src[-1]).write_text(text, encoding="utf-8")
        src += [str(HERE.parent / f"app/src/main/java/app/filterspike/{n}.kt") for n in ("PhotoMemory", "PhotoPlace", "CoverHold")]
        r = subprocess.run([p.JAVA, "-cp", cp, "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler", "-no-stdlib", "-classpath", std,
                            "-d", d + "/cls"] + src, capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr[-3000:])
        sys.exit(subprocess.run([p.JAVA, "-cp", std + os.pathsep + d + "/cls", "app.filterspike.MainKt"]).returncode)


if __name__ == "__main__":
    main()
