package app.filterspike

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

/** NudeNet v3 labels, in the model's output order. */
enum class Label {
    FEMALE_GENITALIA_COVERED, FACE_FEMALE, BUTTOCKS_EXPOSED, FEMALE_BREAST_EXPOSED,
    FEMALE_GENITALIA_EXPOSED, MALE_BREAST_EXPOSED, ANUS_EXPOSED, FEET_EXPOSED,
    BELLY_COVERED, FEET_COVERED, ARMPITS_COVERED, ARMPITS_EXPOSED, FACE_MALE,
    BELLY_EXPOSED, MALE_GENITALIA_EXPOSED, ANUS_COVERED, FEMALE_BREAST_COVERED,
    BUTTOCKS_COVERED
}

/** One detection, in the coordinates of the bitmap passed to [Detector.detect]. */
data class Detection(
    val label: Label,
    val score: Float,
    val box: RectF,
    /** Not from the model: a body area estimated from a face by [Rules] (photo context). */
    val synthetic: Boolean = false,
)

/**
 * Runs NudeNet v3 (320n, YOLOv8n) on one tile with LiteRT on CPU (XNNPACK).
 *
 * Preprocessing matches NudeNet's own pipeline: resize keeping aspect ratio so the
 * long side is 320, pad black on the right and bottom, RGB scaled to 0..1.
 * Not thread-safe: call from one thread.
 */
class Detector(
    context: Context,
    assetName: String = MODEL_ASSET,
    threads: Int = 4,
    useXnnpack: Boolean = false,   // LiteRT 1.0.1's XNNPACK ignored the thread count on a Helio G85
    useGpu: Boolean = false,
) : AutoCloseable {

    /** Serialized GPU kernels in codeCacheDir (cleared on app update): start ~0.3 s instead of ~1.8 s (see [Modesty]). */
    private val gpu: GpuDelegate? = if (useGpu) GpuDelegate(GpuDelegate.Options()
        .setSerializationParams(context.codeCacheDir.absolutePath, "${assetName.substringBefore('.')}_gpu")) else null

    /** Time spent in each stage of the last [detect] call, in nanoseconds (for the benchmark). */
    var lastDrawNs = 0L; private set
    var lastPreNs = 0L; private set
    var lastInvokeNs = 0L; private set
    var lastPostNs = 0L; private set

    /** Debug: when set, each [detect] call saves its 320x320 input tile here as PNG. */
    var dumpDir: java.io.File? = null
    private var dumpIndex = 0

    private val interpreter: Interpreter
    private val nchw: Boolean
    private val input: ByteBuffer
    private val boxesOut: Head
    private val scoresOut: Head
    private val numAnchors: Int
    /** See tools/convert_nudenet.py: the converter records how boxes came out. */
    private val boxLayout: String

    /** One output tensor, [1,C,N] (channelsFirst) or [1,N,C]. */
    private class Head(val index: Int, val shape: IntArray, val channels: Int) {
        val channelsFirst = shape[1] == channels
        val anchors = if (channelsFirst) shape[2] else shape[1]
        val buffer: ByteBuffer = ByteBuffer.allocateDirect(4 * shape.fold(1) { a, b -> a * b })
            .order(ByteOrder.nativeOrder())
        /** Heap copy of [buffer]: one bulk copy is far cheaper than 40k ByteBuffer reads. */
        val values = FloatArray(shape.fold(1) { a, b -> a * b })
        fun load() { buffer.rewind(); buffer.asFloatBuffer().get(values) }
        fun at(c: Int, i: Int): Float =
            if (channelsFirst) values[c * anchors + i] else values[i * channels + c]
    }

    private val tile = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
    private val tileCanvas = Canvas(tile)
    private val pixels = IntArray(SIZE * SIZE)
    private val tileBytes = ByteBuffer.allocateDirect(4 * SIZE * SIZE).order(ByteOrder.nativeOrder())
    private val floats = FloatArray(SIZE * SIZE * 3)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)

    init {
        val fd = context.assets.openFd(assetName)
        val model = FileInputStream(fd.fileDescriptor).channel
            .map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        interpreter = Interpreter(model, Interpreter.Options().apply {
            setNumThreads(threads)
            setUseXNNPACK(useXnnpack)
            gpu?.let { addDelegate(it) }
        })

        val inShape = interpreter.getInputTensor(0).shape()   // [1,320,320,3] or [1,3,320,320]
        nchw = inShape.size == 4 && inShape[1] == 3
        input = ByteBuffer.allocateDirect(4 * SIZE * SIZE * 3).order(ByteOrder.nativeOrder())

        // The converter splits the head into boxes [1,4,N] and scores [1,18,N] (either layout).
        val shapes = (0 until interpreter.outputTensorCount).map { interpreter.getOutputTensor(it).shape() }
        fun find(ch: Int) = shapes.indexOfFirst { it.size == 3 && (it[1] == ch || it[2] == ch) }
            .also { require(it >= 0) { "no output with $ch channels in ${shapes.map { s -> s.contentToString() }}" } }
        boxesOut = find(4).let { Head(it, shapes[it], 4) }
        scoresOut = find(NUM_CLASSES).let { Head(it, shapes[it], NUM_CLASSES) }
        numAnchors = scoresOut.anchors

        boxLayout = runCatching {
            context.assets.open(assetName.removeSuffix(".tflite") + ".json").bufferedReader().readText()
        }.getOrNull()?.let { Regex("\"boxLayout\"\\s*:\\s*\"(\\w+)\"").find(it)?.groupValues?.get(1) }
            ?: "cxcywh"
    }

    val backend = if (useGpu) "gpu" else if (useXnnpack) "xnnpack ${threads}t" else "cpu ${threads}t"

    val shapeInfo: String
        get() = "backend=$backend in=${interpreter.getInputTensor(0).shape().contentToString()} " +
            "boxes=${boxesOut.shape.contentToString()} scores=${scoresOut.shape.contentToString()} " +
            "layout=$boxLayout"

    /** Detects in [region] of [src]; returned boxes are in [src] coordinates. */
    fun detect(src: Bitmap, region: Rect, minScore: Float = 0.2f): List<Detection> {
        val t0 = System.nanoTime()
        val scale = SIZE.toFloat() / max(region.width(), region.height())
        tileCanvas.drawColor(Color.BLACK)
        tileCanvas.drawBitmap(
            src, region,
            RectF(0f, 0f, region.width() * scale, region.height() * scale), paint
        )
        val tDraw = System.nanoTime()
        dumpDir?.let { dir ->
            runCatching {
                java.io.File(dir, "tile_${dumpIndex++}.png").outputStream().use {
                    tile.compress(Bitmap.CompressFormat.PNG, 100, it)
                }
            }
        }
        fillInput()
        val t1 = System.nanoTime()

        boxesOut.buffer.rewind(); scoresOut.buffer.rewind()
        interpreter.runForMultipleInputsOutputs(
            arrayOf(input),
            mapOf(boxesOut.index to boxesOut.buffer, scoresOut.index to scoresOut.buffer)
        )
        val t2 = System.nanoTime()
        boxesOut.load(); scoresOut.load()

        val raw = ArrayList<Detection>()
        var maxCoord = 0f
        for (i in 0 until numAnchors) {
            var best = -1
            var bestScore = minScore
            for (c in 0 until NUM_CLASSES) {
                val s = scoresOut.at(c, i)
                if (s > bestScore) { bestScore = s; best = c }
            }
            if (best < 0) continue
            val b0 = boxesOut.at(0, i); val b1 = boxesOut.at(1, i)
            val b2 = boxesOut.at(2, i); val b3 = boxesOut.at(3, i)
            val cx: Float; val cy: Float; val w: Float; val h: Float
            if (boxLayout == "halfwh_doublec") {
                cx = b2 / 2; cy = b3 / 2; w = b0 * 2; h = b1 * 2
            } else {
                cx = b0; cy = b1; w = b2; h = b3
            }
            maxCoord = max(maxCoord, max(cx, cy))
            raw += Detection(Label.entries[best], bestScore,
                RectF(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        }
        // Some exports emit normalised (0..1) boxes instead of pixels.
        val norm = if (raw.isNotEmpty() && maxCoord <= 1.5f) SIZE.toFloat() else 1f

        val mapped = raw.map { d ->
            val b = d.box
            d.copy(box = RectF(
                region.left + b.left * norm / scale, region.top + b.top * norm / scale,
                region.left + b.right * norm / scale, region.top + b.bottom * norm / scale
            ))
        }
        val result = nms(mapped, 0.45f)
        lastDrawNs = tDraw - t0; lastPreNs = t1 - t0; lastInvokeNs = t2 - t1; lastPostNs = System.nanoTime() - t2
        return result
    }

    /** Fills [floats] in plain Kotlin, then copies it into the direct buffer in one bulk put. */
    private fun fillInput() {
        // copyPixelsToBuffer is a memory copy (getPixels converts per pixel); ints read in little-endian
        // order from its R,G,B,A bytes are 0xAABBGGRR.
        val rgba = ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN && tile.rowBytes == SIZE * 4
        if (rgba) {
            tileBytes.rewind(); tile.copyPixelsToBuffer(tileBytes); tileBytes.rewind()
            tileBytes.asIntBuffer().get(pixels)
        } else tile.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        val rs = if (rgba) 0 else 16; val bs = if (rgba) 16 else 0   // shifts of R and B
        val plane = SIZE * SIZE
        if (nchw) {
            for (i in 0 until plane) {
                val p = pixels[i]
                floats[i] = LUT[(p shr rs) and 0xFF]
                floats[plane + i] = LUT[(p shr 8) and 0xFF]
                floats[2 * plane + i] = LUT[(p shr bs) and 0xFF]
            }
        } else {
            var j = 0
            for (i in 0 until plane) {
                val p = pixels[i]
                floats[j] = LUT[(p shr rs) and 0xFF]
                floats[j + 1] = LUT[(p shr 8) and 0xFF]
                floats[j + 2] = LUT[(p shr bs) and 0xFF]
                j += 3
            }
        }
        input.rewind()
        input.asFloatBuffer().put(floats)
    }

    override fun close() {
        interpreter.close()
        gpu?.close()
    }

    companion object {
        const val MODEL_ASSET = "nudenet_320n.tflite"

        /**
         * The fastest backend that loads: GPU delegate first, then CPU kernels with 4 threads.
         * Must be called on the thread that will run [detect] (GPU delegate requirement).
         */
        fun createBest(context: Context): Detector =
            runCatching { Detector(context, useGpu = true) }.getOrElse { Detector(context, threads = 4) }
        const val SIZE = 320
        const val NUM_CLASSES = 18
        private val LUT = FloatArray(256) { it / 255f }

        fun iou(a: RectF, b: RectF): Float {
            val iw = min(a.right, b.right) - max(a.left, b.left)
            val ih = min(a.bottom, b.bottom) - max(a.top, b.top)
            if (iw <= 0 || ih <= 0) return 0f
            val inter = iw * ih
            return inter / (a.width() * a.height() + b.width() * b.height() - inter)
        }

        /** Per-class non-maximum suppression. Also used to merge results of overlapping tiles. */
        fun nms(dets: List<Detection>, iouThr: Float): List<Detection> {
            val keep = ArrayList<Detection>()
            for (d in dets.sortedByDescending { it.score }) {
                if (keep.none { it.label == d.label && iou(it.box, d.box) > iouThr }) keep += d
            }
            return keep
        }
    }
}
