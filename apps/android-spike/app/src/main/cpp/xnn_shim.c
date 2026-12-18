// Creates LiteRT's XNNPACK delegate with a chosen thread count.
//
// LiteRT 1.4.2 (and 2.1.0 / 2.5.0) applies its default XNNPACK delegate with ONE thread whatever
// Interpreter.Options.numThreads says (in-app 65 ms per region vs 24 ms with 4 threads, 18 Dec 2026).
// The C functions are exported by libtensorflowlite_jni.so, so we call them through dlsym and hand the
// delegate pointer to Java (org.tensorflow.lite.Delegate.getNativeHandle).
#include <android/log.h>
#include <dlfcn.h>
#include <jni.h>
#include <stdint.h>
#include <string.h>

// TfLiteXNNPackDelegateOptions: { int32 num_threads; uint32 flags; pointers... } (xnnpack_delegate.h). We do NOT call
// TfLiteXNNPackDelegateOptionsDefault: it returns the struct by value, so its size/ABI path depends on the LiteRT
// version (a mismatched call corrupted memory in a first attempt). A zeroed buffer larger than any version's struct
// with num_threads set is a valid options value: flags 0 = float graphs only quantized/latest-operator paths off,
// null pointers = no weights cache.
typedef struct { _Alignas(16) unsigned char b[256]; } OptionsBuf;
typedef void *(*CreateFn)(const void *options);
typedef void (*DeleteFn)(void *delegate);

static void *sym(const char *name) {
    void *h = dlopen("libtensorflowlite_jni.so", RTLD_NOW);
    if (!h) __android_log_print(ANDROID_LOG_WARN, "xnnshim", "dlopen failed: %s", dlerror());
    void *f = h ? dlsym(h, name) : NULL;
    if (h && !f) __android_log_print(ANDROID_LOG_WARN, "xnnshim", "symbol %s not found", name);
    return f;
}

JNIEXPORT jlong JNICALL Java_app_filterspike_XnnNative_create(JNIEnv *env, jclass cls, jint threads) {
    (void)env; (void)cls;
    CreateFn create = (CreateFn)sym("TfLiteXNNPackDelegateCreate");
    if (!create) return 0;
    OptionsBuf o;
    memset(&o, 0, sizeof o);
    int32_t t = threads;
    memcpy(o.b, &t, sizeof t);
    void *d = create(&o);
    __android_log_print(ANDROID_LOG_INFO, "xnnshim", "delegate %p with %d threads", d, (int)threads);
    return (jlong)(intptr_t)d;
}

JNIEXPORT void JNICALL Java_app_filterspike_XnnNative_delete(JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    DeleteFn del = (DeleteFn)sym("TfLiteXNNPackDelegateDelete");
    if (del && handle) del((void *)(intptr_t)handle);
}
