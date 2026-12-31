package app.filterspike

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.max

/**
 * Is everybody whose face shows in a photo a small child? Asked about photos that are covered already, never before a cover, to take the cover off
 * (user, 30-31 Dec 2026). The child output of the main model reads the whole photo and gives children in little clothing about 0; the face alone does not
 * have that problem. MediaPipe BlazeFace full range (Apache 2.0) finds the faces, a small net learned from FairFace (CC BY 4.0, faces only) reads the age of
 * each (ml/small_child/age_train.py); it knows ages much better than the main model's own output on a face. Both on the CPU.
 * Not thread-safe: the face thread only, so that no scan waits for it.
 */
class SmallChild(context: Context) : AutoCloseable {
    private val finder = net(context, FINDER_ASSET)
    private val age = net(context, AGE_ASSET)
    private val boxesFirst = finder.getOutputTensor(0).shape().last() == 16
    private val tiles = HashMap<Int, Bitmap>()
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val px = IntArray(Faces.SIZE * Faces.SIZE)
    private val rgb = FloatArray(3 * px.size)
    private val input = ByteBuffer.allocateDirect(4 * rgb.size).order(ByteOrder.nativeOrder())
    private val probs = ByteBuffer.allocateDirect(4 * CELLS).order(ByteOrder.nativeOrder())
    private val boxes = ByteBuffer.allocateDirect(4 * 16 * CELLS).order(ByteOrder.nativeOrder())
    private val prob = FloatArray(CELLS)
    private val box = FloatArray(16 * CELLS)
    private val agePx = IntArray(Faces.AGE_SIZE * Faces.AGE_SIZE)
    private val ageRgb = FloatArray(3 * agePx.size)
    private val ageIn = ByteBuffer.allocateDirect(4 * ageRgb.size).order(ByteOrder.nativeOrder())
    private val ageOut = Array(1) { FloatArray(1) }
    var lastMs = 0.0; private set
    var lastAgeMs = 0.0; private set
    var lastFaces = 0; private set

    private fun net(context: Context, asset: String): Interpreter = context.assets.openFd(asset).let { fd ->
        val model = FileInputStream(fd.fileDescriptor).channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        Interpreter(model, Interpreter.Options().apply { numThreads = 1; useXNNPACK = true })
    }

    /** P(small child) of the face in [photo] that looks oldest; 0 without a face, or when one is too small to tell. */
    fun score(photo: Bitmap): Float {
        val t0 = System.nanoTime()
        val r = Rect(0, 0, photo.width, photo.height)
        val n = Faces.SIZE
        val side = max(r.width(), r.height()).toFloat()
        tile(photo, r, 0f, 0f, side, n).getPixels(px, 0, n, 0, 0, n, n)
        var found = emptyList<Faces.Face>()
        var faint = emptyList<Faces.Face>()
        var faintTurn = 0
        var turned = 0
        for (turn in Faces.TURNS) {   // a baby often lies on its side
            fill(Faces.turned(px, turn))
            probs.rewind(); boxes.rewind()
            finder.runForMultipleInputsOutputs(arrayOf<Any>(input), if (boxesFirst) mapOf<Int, Any>(0 to boxes, 1 to probs) else mapOf<Int, Any>(0 to probs, 1 to boxes))
            probs.rewind(); boxes.rewind()
            probs.asFloatBuffer().get(prob); boxes.asFloatBuffer().get(box)
            val all = Faces.read(prob, box, turn, side / n)
            found = all.filter { it.score >= Faces.SURE }
            turned = turn
            if (found.isNotEmpty()) break
            if (faint.isEmpty()) { faint = all; faintTurn = turn }
        }
        if (found.isEmpty()) { found = faint; turned = faintTurn }
        lastFaces = found.size
        val t1 = System.nanoTime()
        lastMs = (t1 - t0) / 1e6
        var least = 0f
        if (Faces.canTell(found, side)) {
            least = 1f
            val a = Faces.AGE_SIZE
            for (f in found) {
                val cut = max(f.right - f.left, f.bottom - f.top) * Faces.CROP
                tile(photo, r, (f.left + f.right - cut) / 2, (f.top + f.bottom - cut) / 2, cut, a).getPixels(agePx, 0, a, 0, 0, a, a)
                var j = 0
                for (c in Faces.turned(agePx, turned, a)) { ageRgb[j++] = ((c shr 16) and 0xFF) / 255f; ageRgb[j++] = ((c shr 8) and 0xFF) / 255f; ageRgb[j++] = (c and 0xFF) / 255f }
                ageIn.rewind(); ageIn.asFloatBuffer().put(ageRgb); ageIn.rewind()
                age.run(ageIn, ageOut)
                least = minOf(least, ageOut[0][0])
            }
        }
        lastAgeMs = (System.nanoTime() - t1) / 1e6
        return least
    }

    private fun fill(p: IntArray) {
        var j = 0
        for (c in p) { rgb[j++] = LUT[(c shr 16) and 0xFF]; rgb[j++] = LUT[(c shr 8) and 0xFF]; rgb[j++] = LUT[c and 0xFF] }
        input.rewind(); input.asFloatBuffer().put(rgb); input.rewind()
    }

    /** The square at ([left], [top]) with this [side], drawn [size] pixels wide; black outside [region]. Halved in steps: one step would skip most pixels ([Modesty]). */
    private fun tile(src: Bitmap, region: Rect, left: Float, top: Float, side: Float, size: Int): Bitmap {
        var steps = 1
        while (steps < 4 && side > size * steps * 2) steps *= 2
        var out = blank(size * steps)
        val k = size * steps / side
        Canvas(out).apply {
            scale(k, k); translate(-left, -top); clipRect(region)
            drawBitmap(src, 0f, 0f, paint)
        }
        while (steps > 1) {
            steps /= 2
            val half = blank(size * steps)
            Canvas(half).drawBitmap(out, null, Rect(0, 0, half.width, half.height), paint)
            out = half
        }
        return out
    }

    private fun blank(size: Int) = tiles.getOrPut(size) { Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888) }.apply { eraseColor(Color.BLACK) }

    override fun close() { finder.close(); age.close(); tiles.values.forEach { it.recycle() }; tiles.clear() }

    companion object {
        const val FINDER_ASSET = "faces_192.tflite"
        const val AGE_ASSET = "small_child_112.tflite"
        private const val CELLS = Faces.GRID * Faces.GRID
        private val LUT = FloatArray(256) { it / 127.5f - 1f }
    }
}

/** The arithmetic of [SmallChild], without Android. The same is in ml/small_child/face.py. */
object Faces {
    const val SIZE = 192
    const val GRID = 48
    const val AGE_SIZE = 112
    /** The square cut for the age: this many times the longer side of the face. */
    const val CROP = 1.15f
    const val MIN_SCORE = 0.35f
    /** Fainter faces count only when there is none from here up. */
    const val SURE = 0.5f
    const val NMS = 0.3f
    /** Quarter turns that are tried, until one shows a face. */
    val TURNS = intArrayOf(0, 1, 3)
    /** A smaller face (screen pixels) says nothing about the age. */
    const val MIN_FACE = 18f
    /** The largest face must be this much of the photo's long side: a small one may belong to somebody next to the person who matters. */
    const val NEAR = 0.05f
    /** More faces than this: a crowd, no answer. */
    const val MANY = 5

    class Face(val score: Float, val left: Float, val top: Float, val right: Float, val bottom: Float) {
        val side get() = max(right - left, bottom - top)
    }

    /** The square picture after [turn] quarter turns clockwise. */
    fun turned(px: IntArray, turn: Int, n: Int = SIZE): IntArray = when (turn) {
        1 -> IntArray(n * n) { px[(n - 1 - it % n) * n + it / n] }
        3 -> IntArray(n * n) { px[(it % n) * n + n - 1 - it / n] }
        else -> px
    }

    /** Faces of one run of the finder, best first, in pixels of the photo ([scale] = photo pixels for one of the tile). */
    fun read(logits: FloatArray, boxes: FloatArray, turn: Int, scale: Float): List<Face> {
        val out = ArrayList<Face>()
        val cell = SIZE.toFloat() / GRID
        val limit = kotlin.math.ln(MIN_SCORE / (1 - MIN_SCORE))
        for (k in logits.indices.filter { logits[it] >= limit }.sortedByDescending { logits[it] }) {
            val b = boxes.copyOfRange(16 * k, 16 * k + 4)
            val cx = b[0] + (k % GRID + .5f) * cell
            val cy = b[1] + (k / GRID + .5f) * cell
            val (x, y) = when (turn) { 1 -> cy to SIZE - cx; 3 -> SIZE - cy to cx; else -> cx to cy }
            val w = (if (turn == 0) b[2] else b[3]) / 2
            val h = (if (turn == 0) b[3] else b[2]) / 2
            val f = Face(1 / (1 + kotlin.math.exp(-logits[k])), (x - w) * scale, (y - h) * scale, (x + w) * scale, (y + h) * scale)
            if (out.none { iou(it, f) >= NMS }) out += f
        }
        return out
    }

    /** Whether the faces are enough to speak for the whole photo, whose long side is [side]. */
    fun canTell(faces: List<Face>, side: Float): Boolean =
        faces.isNotEmpty() && faces.size <= MANY && faces.all { it.side >= MIN_FACE } && faces.maxOf { it.side } >= NEAR * side

    private fun iou(a: Face, b: Face): Float {
        val w = minOf(a.right, b.right) - max(a.left, b.left)
        val h = minOf(a.bottom, b.bottom) - max(a.top, b.top)
        if (w <= 0 || h <= 0) return 0f
        return w * h / ((a.right - a.left) * (a.bottom - a.top) + (b.right - b.left) * (b.bottom - b.top) - w * h)
    }
}
