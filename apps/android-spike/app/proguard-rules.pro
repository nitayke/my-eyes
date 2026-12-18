# R8 rules for the release build (opt-in: ./gradlew bundlePlayRelease -PminifyRelease=true).
# LiteRT / TFLite call Java from native code (JNI) by class and method name: keep them whole.
-keep class com.google.ai.edge.litert.** { *; }
-keep class org.tensorflow.lite.** { *; }
-keepclasseswithmembernames class * { native <methods>; }
-dontwarn com.google.ai.edge.litert.**
-dontwarn org.tensorflow.lite.**

# The accessibility service and receivers are named in the manifest (aapt keeps those), and
# Ui.kt reads AppOpsManager.checkOpNoThrow by reflection (a framework class, never renamed).
