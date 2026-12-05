package app.filterspike

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.max

/**
 * Exposure-scale classifier on a whole photo region (docs/ml-modesty-plan.md, sections 2-4).
 * Trained in ml/train_student.py (MobileNetV3, 320px). Outputs four sigmoids, see [Scores].
 * Preprocessing matches training: keep aspect, pad right/bottom black, RGB 0..1
 * (ImageNet normalization is inside the model). Not thread-safe: call from one thread.
 */
class Modesty(context: Context, threads: Int = 4, useGpu: Boolean = false) : AutoCloseable {

    /**
     * P(a woman is visible), P(women >= casual), P(women >= revealing), P(man partly dressed),
     * P(explicit nudity, any gender), P(strongly revealing: swimwear, cleavage, belly, upper thigh; level 2
     * without "bare shoulders only"). Older models report nude = 0 (4 outputs) and strong = 0 (5 outputs).
     */
    data class Scores(val woman: Float, val casual: Float, val reveal: Float, val manPartial: Float, val nude: Float,
                      val strong: Float = 0f) {
        /** Per-output maximum: the region score with sub-tiles (ml: max(whole region, 4 corner tiles)). */
        fun max(o: Scores) = Scores(kotlin.math.max(woman, o.woman), kotlin.math.max(casual, o.casual), kotlin.math.max(reveal, o.reveal),
            kotlin.math.max(manPartial, o.manPartial), kotlin.math.max(nude, o.nude), kotlin.math.max(strong, o.strong))
    }

    /** Cover thresholds shipped with this model (assets/modesty_320.json, written by ml/calibrate.py). */
    val thresholds: ModestyThresholds = ModestyThresholds.load(context)

    private val gpu: GpuDelegate? = if (useGpu) GpuDelegate(
        GpuDelegate.Options().setPrecisionLossAllowed(true)   // FP16 on mobile GPU
    ) else null
    private val interpreter: Interpreter
    private val nchw: Boolean
    private val input = ByteBuffer.allocateDirect(4 * 3 * SIZE * SIZE).order(ByteOrder.nativeOrder())
    private val floats = FloatArray(3 * SIZE * SIZE)
    private val pixels = IntArray(SIZE * SIZE)
    private val out: Array<FloatArray>
    private val tile = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(tile)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    var lastInvokeMs = 0L; private set
    /** True for models with the 5th (explicit nudity) output; v1 has only four. */
    val hasNude: Boolean

    init {
        val fd = context.assets.openFd(MODEL_ASSET)
        val model = FileInputStream(fd.fileDescriptor).channel
            .map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        val opts = Interpreter.Options().apply {
            // CPU fallback = XNNPACK: Small 320 ~16-27 ms vs ~100 ms with the plain kernels (tools/bench_phone.sh,
            // Redmi 13). LiteRT 1.0.1's XNNPACK may ignore numThreads; speed matters more here.
            if (gpu != null) addDelegate(gpu) else { numThreads = threads; useXNNPACK = true }
        }
        interpreter = Interpreter(model, opts)
        val shape = interpreter.getInputTensor(0).shape()
        nchw = shape.size == 4 && shape[1] == 3
        out = Array(1) { FloatArray(interpreter.getOutputTensor(0).shape().last()) }
        hasNude = out[0].size > 4
    }

    fun classify(src: Bitmap, region: Rect): Scores {
        val r = Rect(region).apply { intersect(0, 0, src.width, src.height) }
        canvas.drawColor(Color.BLACK)
        val s = SIZE.toFloat() / max(r.width(), r.height())
        canvas.drawBitmap(src, r, Rect(0, 0, (r.width() * s).toInt(), (r.height() * s).toInt()), paint)
        tile.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        val plane = SIZE * SIZE
        if (nchw) {
            for (i in 0 until plane) {
                val p = pixels[i]
                floats[i] = ((p shr 16) and 0xFF) / 255f
                floats[plane + i] = ((p shr 8) and 0xFF) / 255f
                floats[2 * plane + i] = (p and 0xFF) / 255f
            }
        } else {
            var j = 0
            for (i in 0 until plane) {
                val p = pixels[i]
                floats[j] = ((p shr 16) and 0xFF) / 255f
                floats[j + 1] = ((p shr 8) and 0xFF) / 255f
                floats[j + 2] = (p and 0xFF) / 255f
                j += 3
            }
        }
        input.rewind()
        input.asFloatBuffer().put(floats)
        val t = System.nanoTime()
        interpreter.run(input, out)
        lastInvokeMs = (System.nanoTime() - t) / 1_000_000
        val o = out[0]
        return Scores(o[0], o[1], o[2], o[3], if (o.size > 4) o[4] else 0f, if (o.size > 5) o[5] else 0f)
    }

    override fun close() {
        interpreter.close()
        gpu?.close()
        tile.recycle()
    }

    companion object {
        const val MODEL_ASSET = "modesty_320.tflite"
        const val SIZE = 320

        fun createBest(context: Context): Modesty =
            runCatching { Modesty(context, useGpu = true) }.getOrElse { Modesty(context, threads = 4) }
    }
}
