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
import java.util.concurrent.Executors
import kotlin.math.max

/**
 * Exposure-scale classifier on a whole photo region (docs/ml-modesty-plan.md, sections 2-4).
 * Trained in ml/train_student.py (MobileNetV3, 320px). Outputs four sigmoids, see [Scores].
 * Preprocessing matches training: keep aspect, pad right/bottom black, RGB 0..1
 * (ImageNet normalization is inside the model). Not thread-safe: call from one thread.
 */
class Modesty(context: Context, threads: Int = 4, useGpu: Boolean = false, lanes: Int = 1, hybrid: Boolean = false) : AutoCloseable {

    /**
     * P(a woman is visible), P(women >= casual), P(women >= revealing), P(man partly dressed),
     * P(explicit nudity, any gender), P(strongly revealing: swimwear, cleavage, belly, upper thigh; level 2
     * without "bare shoulders only"). Older models report nude = 0 (4 outputs) and strong = 0 (5 outputs).
     */
    data class Scores(val woman: Float, val casual: Float, val reveal: Float, val manPartial: Float, val nude: Float,
                      val strong: Float = 0f,
                      /** P(the picture is of a small child and no grown person), the 16th output (ml/small_child); 0 = a model without it. */
                      val child: Float = 0f,
                      /** The same for the face that looks oldest, asked after the photo was covered ([SmallChild]); negative = not asked. */
                      val face: Float = -1f) {
        /** The middle of two answers about the same photo, in log-odds (as ml/second_look.py). */
        fun mean(o: Scores) = Scores(mid(woman, o.woman), mid(casual, o.casual), mid(reveal, o.reveal), mid(manPartial, o.manPartial),
            mid(nude, o.nude), mid(strong, o.strong), if (child == 0f && o.child == 0f) 0f else mid(child, o.child))

        private fun logit(p: Float): Float { val q = p.coerceIn(1e-6f, 1 - 1e-6f); return kotlin.math.ln(q / (1 - q)) }
        private fun mid(a: Float, b: Float): Float = 1 / (1 + kotlin.math.exp(-(logit(a) + logit(b)) / 2))
    }

    /** Cover thresholds shipped with this model, per sensitivity setting (assets/modesty_320.json, ml/calibrate.py). */
    private val thresholdSets: Map<Sensitivity, ModestyThresholds> = ModestyThresholds.load(context)
    fun thresholds(s: Sensitivity): ModestyThresholds = thresholdSets.getValue(s)

    private val gpus = ArrayList<GpuDelegate>()
    /** XNNPACK delegates created through the JNI shim (real thread count); closed after the interpreters. */
    private val xnn = ArrayList<XnnpackDelegate>()
    /**
     * CPU only: LiteRT 1.4.2's XNNPACK runs on ONE thread whatever `numThreads` says (in-app 65.8 ms per region vs 24 ms
     * with 4 threads in benchmark_model, 18 Dec 2026), so a scan's regions are classified by [lanes] independent
     * single-thread classifiers at once: this one (caller thread) plus these helpers on [pool].
     */
    private val helpers: List<Modesty> = if (useGpu || lanes <= 1) emptyList() else List(lanes - 1) { Modesty(context, threads, false, 1) }
    private val pool = if (helpers.isEmpty()) null else Executors.newFixedThreadPool(helpers.size) { r ->
        Thread({
            android.os.Process.setThreadPriority(Exp.int("prio", android.os.Process.THREAD_PRIORITY_LESS_FAVORABLE))
            r.run()
        }, "modesty-lane").apply { isDaemon = true }
    }
    /**
     * Hybrid (experiment, spike only, `exp.txt` hybrid=1): this instance is the CPU classifier and [gpuPart] a second
     * classifier on the GPU; each scan's regions are split about 1:2 and run at the same time (benchmark: GPU + XNNPACK
     * together ~7 ms per image).
     */
    private val gpuPart: Modesty? = if (hybrid && !useGpu) Modesty(context, threads, true, 1) else null
    private val hybridPool = if (gpuPart == null) null else Executors.newSingleThreadExecutor { r ->
        Thread({
            android.os.Process.setThreadPriority(Exp.int("prio", android.os.Process.THREAD_PRIORITY_LESS_FAVORABLE))
            r.run()
        }, "modesty-cpu-part").apply { isDaemon = true }
    }
    private val interpreter: Interpreter
    /**
     * The same model resized to [BATCH] images per call, GPU only: Large 320 on the Redmi 13 costs 32 ms at
     * batch 1 and 88 ms at batch 4 (22 ms per image, TFLite benchmark_model, 6 Dec 2026). On XNNPACK a batch
     * saves nothing (ml/RESULTS.md), so the CPU fallback has none.
     */
    private val batchInterpreter: Interpreter?
    private val nchw: Boolean
    private val inputSize: Int
    private val input: ByteBuffer
    private val batchInput: ByteBuffer?
    private val floats: FloatArray
    private val pixels: IntArray
    /** The tile's raw bytes (R,G,B,A): copyPixelsToBuffer is a memory copy; getPixels converts per pixel. */
    private val tileBytes: ByteBuffer
    private val out: Array<FloatArray>
    private val batchOut: Array<FloatArray>
    private val tile: Bitmap
    private val canvas: Canvas
    /** Intermediate 2x and 4x tiles for progressive halving when a region is >2x or >4x [inputSize] (full-screen photos). */
    private var midTile: Bitmap? = null
    private var midCanvas: Canvas? = null
    private var farTile: Bitmap? = null
    private var farCanvas: Canvas? = null
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    var lastInvokeMs = 0L; private set
    /** Summed time per stage since [resetTimes], in nanoseconds: draw (scale + letterbox), pixels, float fill, invoke. */
    val stageNs = LongArray(4)
    fun resetTimes() = stageNs.fill(0)
    private val threadCount = threads
    private val onGpu = useGpu
    private val backendName: String get() = if (onGpu) "gpu" else if (xnn.isNotEmpty()) "xnnpack ${threadCount}t (shim)" else "xnnpack 1t (default delegate)"
    val backend: String get() = backendName + (if (batchInterpreter != null) ", batch $BATCH" else "") +
        (if (helpers.isNotEmpty()) ", ${helpers.size + 1} lanes" else "") + (if (gpuPart != null) ", hybrid gpu+cpu" else "")
    /** True for models with the 5th (explicit nudity) output; v1 has only four. */
    val hasNude: Boolean

    init {
        val fd = context.assets.openFd(MODEL_ASSET)
        val model = FileInputStream(fd.fileDescriptor).channel
            .map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        // The GPU delegate compiles its kernels at start (~1.8 s for Large on the Redmi 13); the serialized
        // kernels load in ~0.3 s. codeCacheDir is cleared on every app update, so a new model never meets
        // kernels compiled for the old one. One delegate per interpreter (a delegate cannot be shared).
        fun options(token: String) = Interpreter.Options().apply {
            // CPU fallback = XNNPACK: Small 320 ~16-27 ms vs ~100 ms with the plain kernels (tools/bench_phone.sh,
            // Redmi 13). LiteRT 1.0.1's XNNPACK may ignore numThreads; speed matters more here.
            if (useGpu) addDelegate(GpuDelegate(GpuDelegate.Options()
                .setPrecisionLossAllowed(true)   // FP16 on mobile GPU
                .setSerializationParams(context.codeCacheDir.absolutePath, "${token}_${fd.declaredLength}")
            ).also { gpus += it })
            else {
                val d = if (threads > 1) XnnpackDelegate.create(threads) else null
                if (d != null) { xnn += d; addDelegate(d); useXNNPACK = false }   // the default delegate ignores numThreads
                else { numThreads = threads; useXNNPACK = true }
            }
        }
        var createdInterpreter: Interpreter? = null
        try {
            createdInterpreter = Interpreter(model, options("modesty_b1"))
            interpreter = createdInterpreter
            val shape = interpreter.getInputTensor(0).shape()
            nchw = shape.size == 4 && shape[1] == 3
            inputSize = if (nchw) shape[2] else shape[1]
            val nOut = interpreter.getOutputTensor(0).shape().last()
            out = Array(1) { FloatArray(nOut) }
            hasNude = nOut > 4
            // Resizing a delegated graph undoes the delegate and re-applies it at allocateTensors (once, here).
            batchInterpreter = if (useGpu) runCatching {
                Interpreter(model, options("modesty_b$BATCH")).apply {
                    resizeInput(0, if (nchw) intArrayOf(BATCH, 3, inputSize, inputSize) else intArrayOf(BATCH, inputSize, inputSize, 3))
                    allocateTensors()
                }
            }.getOrNull() else null
        } catch (e: Throwable) {
            runCatching { pool?.shutdownNow() }
            runCatching { hybridPool?.shutdownNow() }
            runCatching { gpuPart?.close() }
            helpers.forEach { runCatching { it.close() } }
            runCatching { createdInterpreter?.close() }
            xnn.forEach { runCatching { it.close() } }
            gpus.forEach { runCatching { it.close() } }
            throw e
        }
        input = ByteBuffer.allocateDirect(4 * 3 * inputSize * inputSize).order(ByteOrder.nativeOrder())
        pixels = IntArray(inputSize * inputSize)
        tileBytes = ByteBuffer.allocateDirect(4 * inputSize * inputSize).order(ByteOrder.nativeOrder())
        tile = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        canvas = Canvas(tile)
        batchOut = Array(BATCH) { FloatArray(out[0].size) }
        batchInput = batchInterpreter?.let { ByteBuffer.allocateDirect(4 * 3 * inputSize * inputSize * BATCH).order(ByteOrder.nativeOrder()) }
        floats = FloatArray(3 * inputSize * inputSize * (if (batchInterpreter != null) BATCH else 1))
    }

    /** Images per call for the next [remaining] regions: a padded batch beats 3 single calls (88 vs 96 ms). */
    fun chunk(remaining: Int): Int =
        if (gpuPart != null) minOf(remaining, 6) else
        if (batchInterpreter != null && remaining >= 3) minOf(BATCH, remaining) else minOf(remaining, helpers.size + 1)

    fun classify(src: Bitmap, region: Rect): Scores = classify(src, listOf(region))[0]

    /** Scores for up to [BATCH] regions in one model call (one call per region without a batch model). */
    fun classify(src: Bitmap, regions: List<Rect>): List<Scores> {
        val g = gpuPart ?: return classifyLocal(src, regions)
        val pool = hybridPool!!
        // GPU takes two thirds (at most BATCH per call), the CPU the rest, in parallel.
        val nCpu = regions.size / 3
        val cpuFuture = if (nCpu > 0) pool.submit<List<Scores>> { classifyLocal(src, regions.takeLast(nCpu)) } else null
        val gpuScores = g.classify(src, regions.take(regions.size - nCpu))
        for (k in 0 until 4) { stageNs[k] += g.stageNs[k] }
        g.resetTimes()
        return gpuScores + (cpuFuture?.get() ?: emptyList())
    }

    private fun classifyLocal(src: Bitmap, regions: List<Rect>): List<Scores> {
        val batched = regions.size > 1 && batchInterpreter != null
        if (regions.size > 1 && !batched) return classifyLanes(src, regions)
        require(regions.size <= BATCH)
        for ((k, region) in regions.withIndex()) fillTile(src, region, k * 3 * inputSize * inputSize)
        val tPut = System.nanoTime()
        // A short batch is padded with whatever the last call left in the buffer (those scores are dropped).
        val buf = if (batched) batchInput!! else input
        buf.rewind()
        buf.asFloatBuffer().put(floats, 0, 3 * inputSize * inputSize * regions.size)
        buf.rewind()
        val o = if (batched) batchOut else out
        val t = System.nanoTime()
        try { (if (batched) batchInterpreter!! else interpreter).run(buf, o) }
        catch (e: RuntimeException) { throw if (onGpu) GpuError(e) else e }
        val t4 = System.nanoTime()
        lastInvokeMs = (t4 - t) / 1_000_000
        stageNs[2] += t - tPut; stageNs[3] += t4 - t
        return regions.indices.map { k -> o[k].let {
            Scores(it[0], it[1], it[2], it[3], if (it.size > 4) it[4] else 0f, if (it.size > 5) it[5] else 0f,
                if (it.size > CHILD_OUT) it[CHILD_OUT] else 0f) } }
    }

    /** Regions one per lane at a time (this thread takes the first); stage times add up across lanes (CPU time, not wall). */
    private fun classifyLanes(src: Bitmap, regions: List<Rect>): List<Scores> {
        val p = pool ?: return regions.map { classify(src, it) }
        val result = arrayOfNulls<Scores>(regions.size)
        var i = 0
        while (i < regions.size) {
            val base = i
            val n = minOf(helpers.size + 1, regions.size - base)
            val futures = (1 until n).map { k -> p.submit<Scores> { helpers[k - 1].classify(src, regions[base + k]) } }
            result[base] = classify(src, regions[base])
            futures.forEachIndexed { k, f -> result[base + k + 1] = f.get() }
            i += n
        }
        for (h in helpers) { for (k in 0 until 4) stageNs[k] += h.stageNs[k]; h.resetTimes() }
        return result.map { it!! }
    }

    /**
     * Largest score difference between one batched call and single calls on the same 4 synthetic photos
     * (FP16 on the GPU may round them differently), or null without a batch model. Also warms both up.
     */
    fun batchSelfCheck(): Float? {
        if (batchInterpreter == null) return null
        val bmp = Bitmap.createBitmap(2 * inputSize, 2 * inputSize, Bitmap.Config.ARGB_8888)
        val rnd = java.util.Random(7)
        val px = IntArray(bmp.width * bmp.height) { i ->
            val x = i % bmp.width; val y = i / bmp.width
            Color.rgb((x * 255 / bmp.width + rnd.nextInt(40)) and 0xFF, (y * 255 / bmp.height) and 0xFF, rnd.nextInt(256))
        }
        bmp.setPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        val rs = listOf(Rect(0, 0, inputSize, inputSize), Rect(inputSize, 0, 2 * inputSize, inputSize), Rect(0, inputSize, 2 * inputSize, 2 * inputSize), Rect(100, 50, 500, 600))
        val single = rs.map { classify(bmp, it) }
        val batch = classify(bmp, rs)
        bmp.recycle()
        fun v(s: Scores) = floatArrayOf(s.woman, s.casual, s.reveal, s.manPartial, s.nude, s.strong)
        return single.indices.maxOf { k -> v(single[k]).zip(v(batch[k])).maxOf { (a, b) -> kotlin.math.abs(a - b) } }
    }

    /** Letterboxes [region] of [src] into the tile and writes it as RGB 0..1 floats at [at] in [floats]. */
    private fun fillTile(src: Bitmap, region: Rect, at: Int) {
        val t0 = System.nanoTime()
        val r = Rect(region).apply { intersect(0, 0, src.width, src.height) }
        canvas.drawColor(Color.BLACK)
        val longSide = max(r.width(), r.height())
        if (longSide > 0) {
            val s = inputSize.toFloat() / longSide
            val dw = max(1, (r.width() * s).toInt()).coerceAtMost(inputSize)
            val dh = max(1, (r.height() * s).toInt()).coerceAtMost(inputSize)
            // Single-step Canvas.drawBitmap only samples 2x2 texels without mipmapping, skipping ~90% of pixels on a
            // full-screen 1080x2000 photo (phone nude .34 vs .06 antialiased, 27 Dec 2026). Progressive 2x halving into
            // 4*dst -> 2*dst -> dst makes the last steps exact 2x2 area averages with every source pixel sampled.
            when {
                longSide > inputSize * 4 -> {
                    val ft = farTile ?: Bitmap.createBitmap(inputSize * 4, inputSize * 4, Bitmap.Config.ARGB_8888)
                        .apply { setHasMipMap(true) }.also { farTile = it; farCanvas = Canvas(it) }
                    val mt = midTile ?: Bitmap.createBitmap(inputSize * 2, inputSize * 2, Bitmap.Config.ARGB_8888)
                        .apply { setHasMipMap(true) }.also { midTile = it; midCanvas = Canvas(it) }
                    farCanvas!!.drawColor(Color.BLACK)
                    midCanvas!!.drawColor(Color.BLACK)
                    farCanvas!!.drawBitmap(src, r, Rect(0, 0, dw * 4, dh * 4), paint)
                    midCanvas!!.drawBitmap(ft, Rect(0, 0, dw * 4, dh * 4), Rect(0, 0, dw * 2, dh * 2), paint)
                    canvas.drawBitmap(mt, Rect(0, 0, dw * 2, dh * 2), Rect(0, 0, dw, dh), paint)
                }
                longSide > inputSize * 2 -> {
                    val mt = midTile ?: Bitmap.createBitmap(inputSize * 2, inputSize * 2, Bitmap.Config.ARGB_8888)
                        .apply { setHasMipMap(true) }.also { midTile = it; midCanvas = Canvas(it) }
                    midCanvas!!.drawColor(Color.BLACK)
                    midCanvas!!.drawBitmap(src, r, Rect(0, 0, dw * 2, dh * 2), paint)
                    canvas.drawBitmap(mt, Rect(0, 0, dw * 2, dh * 2), Rect(0, 0, dw, dh), paint)
                }
                else -> canvas.drawBitmap(src, r, Rect(0, 0, dw, dh), paint)
            }
        }
        val t1 = System.nanoTime()
        // Ints read in native (little-endian) order from R,G,B,A bytes are 0xAABBGGRR.
        val rgba = ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN && tile.rowBytes == inputSize * 4
        if (rgba) {
            tileBytes.rewind(); tile.copyPixelsToBuffer(tileBytes); tileBytes.rewind()
            tileBytes.asIntBuffer().get(pixels)
        } else tile.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        val t2 = System.nanoTime()
        val rs = if (rgba) 0 else 16; val bs = if (rgba) 16 else 0   // shifts of R and B
        val plane = inputSize * inputSize
        if (nchw) {
            for (i in 0 until plane) {
                val p = pixels[i]
                floats[at + i] = LUT[(p shr rs) and 0xFF]
                floats[at + plane + i] = LUT[(p shr 8) and 0xFF]
                floats[at + 2 * plane + i] = LUT[(p shr bs) and 0xFF]
            }
        } else {
            var j = at
            for (i in 0 until plane) {
                val p = pixels[i]
                floats[j] = LUT[(p shr rs) and 0xFF]
                floats[j + 1] = LUT[(p shr 8) and 0xFF]
                floats[j + 2] = LUT[(p shr bs) and 0xFF]
                j += 3
            }
        }
        stageNs[0] += t1 - t0; stageNs[1] += t2 - t1; stageNs[2] += System.nanoTime() - t2
    }

    override fun close() {
        ModelState.closed(this)
        pool?.shutdownNow()
        hybridPool?.shutdownNow()
        gpuPart?.close()
        helpers.forEach { it.close() }
        interpreter.close()
        batchInterpreter?.close()
        xnn.forEach { it.close() }
        gpus.forEach { it.close() }
        midTile?.recycle(); midTile = null; midCanvas = null
        farTile?.recycle(); farTile = null; farCanvas = null
        tile.recycle()
    }

    /** The GPU started but failed while the model ran (a lost context, no memory left). The CPU can still do it ([createBest]). */
    class GpuError(cause: Throwable) : RuntimeException("model on the GPU", cause)

    companion object {
        const val MODEL_ASSET = "modesty_320.tflite"
        const val SIZE = 320
        const val BATCH = 4
        /** Outputs 6 to 14 are the body zones, which the app does not use. */
        private const val CHILD_OUT = 15
        /** x / 255 for every byte: the same floats as the division, without dividing 300k times per region. */
        private val LUT = FloatArray(256) { it / 255f }

        /**
         * GPU by default since 20 Dec 2026 (mv4s on the Redmi 13, Facebook / TikTok / YouTube scroll A/B, apps/android-spike/CLAUDE.md):
         * ~20 ms per region vs 42-124 ms on CPU XNNPACK 4t, latency down 0-40%, jank about the same (+-1 pt). Falls back
         * to CPU XNNPACK if the GPU delegate cannot start. `exp.txt` gpu=0 forces the CPU (spike only), [gpu] = false after a [GpuError].
         */
        fun createBest(context: Context, gpu: Boolean = true): Modesty {
            ModelState.loading()
            return runCatching { create(context, gpu) }
                .onSuccess { ModelState.loaded(it) }.onFailure { ModelState.failed() }
                .getOrThrow()
        }

        private fun create(context: Context, gpu: Boolean): Modesty {
            fun cpu() = Modesty(context, threads = Exp.int("threads", 4), useGpu = false,
                lanes = Exp.int("lanes", if (XnnpackDelegate.available) 1 else 3), hybrid = gpu && Exp.int("hybrid", 0) == 1)
            if (!gpu || Exp.int("gpu", 1) == 0) return cpu()
            return runCatching { Modesty(context, threads = Exp.int("threads", 4), useGpu = true) }.getOrElse { cpu() }
        }
    }
}
