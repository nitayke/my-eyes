package app.filterspike

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.util.Log
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.ln

/**
 * Photo-cell map (ml/cellmap.py, CellNet): one photo / avatar logit per 32 px cell of the content area, fed to
 * [PhotoRegions.find] instead of (or together with) its colour rules. Input = every 8th screen pixel from the
 * content's top-left corner (the same samples PhotoRegions reads), RGB 0..1, NHWC, zero-padded right/bottom to a
 * multiple of the sidecar's `pad` (a net that halves the picture five times needs 32; without it, one cell). The model is fully convolutional: the input is resized to each content size (checked on the PC:
 * resized TFLite = torch within 3e-5). XNNPACK CPU: ~3 ms per screen on the Redmi 13 (tools/bench_cellmap.sh).
 * Not thread-safe: call from the scan worker only.
 */
class CellMap(context: Context, threads: Int = 4) : AutoCloseable {

    /** Cell threshold on max(photo, avatar) probability: assets/cellmap.json, or (spike only) files/cellmap_thr. */
    val threshold: Float
    private val sample: Int
    private val stride: Int
    private val pad: Int
    private val logitThr: Float
    private val xnn: XnnpackDelegate?
    private val interpreter: Interpreter
    private var shape = IntArray(0)
    private var input: ByteBuffer? = null
    private var floats = FloatArray(0)
    private var out: Array<Array<Array<FloatArray>>> = emptyArray()
    var lastMs = 0.0; private set

    init {
        val fd = context.assets.openFd(MODEL_ASSET)
        val model = FileInputStream(fd.fileDescriptor).channel
            .map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        // The default XNNPACK delegate runs on one thread whatever numThreads says (see XnnpackDelegate / xnn_shim.c).
        val d = if (threads > 1) XnnpackDelegate.create(Exp.int("cellthreads", threads)) else null
        xnn = d
        interpreter = Interpreter(model, Interpreter.Options().apply {
            if (d != null) { addDelegate(d); useXNNPACK = false } else { numThreads = threads; useXNNPACK = true }
        })
        val sidecar = runCatching {
            JSONObject(context.assets.open(SIDECAR).bufferedReader().use { it.readText() })
        }.getOrNull()
        val shipped = sidecar?.optDouble("thr", DEFAULT_THR.toDouble())?.toFloat() ?: DEFAULT_THR
        val down = sidecar?.optInt("down", PhotoRegions.SAMPLE) ?: PhotoRegions.SAMPLE
        sample = if (down == 4 || down == 8) down else PhotoRegions.SAMPLE
        stride = (PhotoRegions.SAMPLE * PhotoRegions.CELL) / sample
        pad = (sidecar?.optInt("pad", stride) ?: stride).let { if (it >= stride && it % stride == 0) it else stride }
        // Spike only: `adb shell "echo 0.1 > <files>/cellmap_thr"` and restart the service to try another threshold.
        val override = if (!BuildConfig.DEBUG_TOOLS) null else runCatching {
            File(context.getExternalFilesDir(null), "cellmap_thr").readText().trim().toFloat()
        }.getOrNull()
        threshold = (override ?: shipped).coerceIn(0.001f, 0.999f)
        logitThr = ln(threshold / (1 - threshold))
        Log.i("FilterSpike", "cellmap loaded, down=$sample stride=$stride pad=$pad threshold=$threshold${if (override != null) " (override)" else ""}")
    }

    /**
     * Photo cells of [content] (bitmap coordinates) as PhotoRegions expects them: gw x gh row-major, gw = (w / 8) / 4,
     * gh = (h / 8) / 4. Null when the content is smaller than one cell.
     */
    fun mask(bmp: Bitmap, content: Rect): BooleanArray? {
        val t0 = System.nanoTime()
        val sw = content.width() / sample; val sh = content.height() / sample
        val gw = sw / stride; val gh = sh / stride
        if (gw == 0 || gh == 0) return null
        val pw = (sw + pad - 1) / pad * pad; val ph = (sh + pad - 1) / pad * pad
        if (!shape.contentEquals(intArrayOf(ph, pw))) {
            interpreter.resizeInput(0, intArrayOf(1, ph, pw, 3))
            interpreter.allocateTensors()
            shape = intArrayOf(ph, pw)
            input = ByteBuffer.allocateDirect(4 * ph * pw * 3).order(ByteOrder.nativeOrder())
            floats = FloatArray(ph * pw * 3)
            out = Array(1) { Array(ph / stride) { Array(pw / stride) { FloatArray(2) } } }
        }
        val raw = PhotoRegions.readPixels(bmp)   // 0xAABBGGRR: R is the low byte
        val bw = bmp.width
        floats.fill(0f)
        for (y in 0 until sh) {
            val row = (content.top + y * sample) * bw + content.left
            var k = y * pw * 3
            for (x in 0 until sw) {
                val p = raw[row + x * sample]
                floats[k] = (p and 0xFF) * INV255
                floats[k + 1] = ((p shr 8) and 0xFF) * INV255
                floats[k + 2] = ((p shr 16) and 0xFF) * INV255
                k += 3
            }
        }
        val buf = input!!
        buf.rewind(); buf.asFloatBuffer().put(floats); buf.rewind()
        interpreter.run(buf, out)
        val o = out[0]
        val mask = BooleanArray(gw * gh)
        for (cy in 0 until gh) for (cx in 0 until gw) {
            val c = o[cy][cx]
            mask[cy * gw + cx] = c[0] >= logitThr || c[1] >= logitThr
        }
        lastMs = (System.nanoTime() - t0) / 1e6
        return mask
    }

    override fun close() { interpreter.close(); xnn?.close() }

    companion object {
        const val MODEL_ASSET = "cellmap.tflite"
        const val SIDECAR = "cellmap.json"
        /** Region-level sweep on dev (ml/RESULTS.md "where the extra area comes from"): no person photo missed. */
        private const val DEFAULT_THR = 0.2f
        private const val INV255 = 1f / 255f
    }
}
