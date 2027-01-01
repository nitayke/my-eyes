# R8 rules for release builds (off for one build: -PminifyRelease=false).
# LiteRT / TFLite call Java from native code (JNI) by class and method name: keep them whole.
-keep class com.google.ai.edge.litert.** { *; }
-keep class org.tensorflow.lite.** { *; }
-keepclasseswithmembernames class * { native <methods>; }
# Static JNI names in src/main/cpp/xnn_shim.c (Java_app_filterspike_XnnNative_create/_delete) require the exact class name.
-keep class app.filterspike.XnnNative { static native <methods>; }
-dontwarn com.google.ai.edge.litert.**
-dontwarn org.tensorflow.lite.**

# The accessibility service and receivers are named in the manifest (aapt keeps those), and
# Ui.kt reads AppOpsManager.checkOpNoThrow by reflection (a framework class, never renamed).

# Crash reports: Play reads the mapping out of the bundle; line numbers must be there for it.
-keepattributes SourceFile,LineNumberTable
-renamesourcefileattribute SourceFile

# Dead code of the Material library: we have no date picker, but androidx.fragment's own rules keep every Fragment, and with it this call to the
# bar-colour setters that Android 15 deprecated (Play reports them).
-assumenosideeffects class com.google.android.material.internal.EdgeToEdgeUtils { static void applyEdgeToEdge(...); }
