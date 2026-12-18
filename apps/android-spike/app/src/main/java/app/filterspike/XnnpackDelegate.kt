package app.filterspike

import org.tensorflow.lite.Delegate

internal object XnnNative {
    @JvmStatic external fun create(threads: Int): Long
    @JvmStatic external fun delete(handle: Long)
}

/**
 * LiteRT's XNNPACK delegate with a real thread count (see `src/main/cpp/xnn_shim.c`: the Java option `numThreads` is
 * ignored by the default delegate, which runs on one thread). [create] returns null when the shim or the C symbols are
 * missing; the caller then falls back to the default delegate. Close it after the interpreters that use it.
 */
class XnnpackDelegate private constructor(private var handle: Long) : Delegate {
    override fun getNativeHandle(): Long = handle

    override fun close() {
        if (handle != 0L) { XnnNative.delete(handle); handle = 0L }
    }

    companion object {
        private val loaded: Boolean by lazy {
            runCatching { System.loadLibrary("tensorflowlite_jni"); System.loadLibrary("xnnshim"); true }
                .onFailure { android.util.Log.w("xnnshim", "load failed", it) }.getOrDefault(false)
        }

        val available: Boolean get() = loaded

        fun create(threads: Int): XnnpackDelegate? {
            if (!loaded) return null
            val h = runCatching { XnnNative.create(threads) }.getOrDefault(0L)
            return if (h != 0L) XnnpackDelegate(h) else null
        }
    }
}
