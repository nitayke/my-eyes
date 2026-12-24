import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

// Release signing (upload key for Play App Signing). The keystore and its passwords never enter
// git: they come from keystore.properties next to settings.gradle.kts (gitignored), or from the
// environment. Without them, bundleRelease still builds, but the AAB is unsigned.
val keystoreProps = Properties().apply {
    val f = rootProject.file("keystore.properties")
    if (f.exists()) f.inputStream().use(::load)
}
fun signingValue(key: String, env: String): String? =
    keystoreProps.getProperty(key) ?: System.getenv(env)

// Opt-in metrics endpoint (spec 6.2.8, supabase/README.md). Not secret, but project-specific, so it stays out of
// git: metrics.properties next to settings.gradle.kts (gitignored), or -PmetricsUrl=... / -PmetricsKey=...
// Empty URL: the app counts and shows the consent switch, but sends nothing.
val metricsProps = Properties().apply {
    val f = rootProject.file("metrics.properties")
    if (f.exists()) f.inputStream().use(::load)
}
fun metricsValue(key: String): String =
    (project.findProperty(key) as String?) ?: metricsProps.getProperty(key) ?: ""

// Collector error-report upload endpoint & token (spec 6.2.7, user 17 Dec 2026). Used ONLY by the
// `collector` flavor; never compiled into `play` or `spike`. Gitignored: collector.properties.
val collectorProps = Properties().apply {
    val f = rootProject.file("collector.properties")
    if (f.exists()) f.inputStream().use(::load)
}
fun collectorValue(key: String): String =
    (project.findProperty(key) as String?) ?: collectorProps.getProperty(key) ?: ""
fun quoted(s: String) = "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\""

android {
    namespace = "app.filterspike"   // code namespace only; users never see it
    compileSdk = 36
    ndkVersion = "27.0.12077973"   // XNNPACK thread shim (src/main/cpp); AGP downloads it when missing

    defaultConfig {
        // Permanent: the Play listing is bound to it. Neutral on purpose (spec 8.1).
        applicationId = "app.enay"
        minSdk = 30          // takeScreenshot() requires API 30 (Android 11)
        targetSdk = 36       // Play: new apps and updates must target API 36 from 31 Aug 2026
        // Every upload to Play needs a higher versionCode. Bump both by hand per release.
        versionCode = 7
        versionName = "0.5.0-beta7"
        externalNativeBuild { cmake { abiFilters("arm64-v8a", "armeabi-v7a") } }
    }

    externalNativeBuild { cmake { path = file("src/main/cpp/CMakeLists.txt"); version = "3.22.1" } }

    flavorDimensions += "dist"
    productFlavors {
        // Internal developer spike: debug tools, no consent gate, plus error-report (FP/FN) and
        // optional routine full-screen capture upload to private Supabase buckets (user 17 Dec 2026).
        // Keeps the old applicationId so it installs next to the Play build without replacing it.
        create("spike") {
            dimension = "dist"
            applicationId = "app.filterspike"
            versionNameSuffix = "-spike"
            buildConfigField("boolean", "DEBUG_TOOLS", "true")
            buildConfigField("boolean", "REQUIRE_CONSENT", "false")
            buildConfigField("long", "BETA_EXPIRY_EPOCH_MS", "0L")
            buildConfigField("boolean", "METRICS_ENABLED", "true")
            buildConfigField("String", "METRICS_URL", quoted(metricsValue("metricsUrl")))
            buildConfigField("String", "METRICS_KEY", quoted(metricsValue("metricsKey")))
            buildConfigField("String", "COLLECTOR_URL", quoted(collectorValue("collectorUrl")))
            buildConfigField("String", "ROUTINE_URL", quoted(collectorValue("routineUrl")))
            buildConfigField("String", "COLLECTOR_TOKEN", quoted(collectorValue("collectorToken")))
        }
        // Google Play closed testing. No debug dumps, no image collection/upload code at all
        // (compiles src/noCollector), prominent disclosure + consent before the service does anything (spec 8.4.2).
        create("play") {
            dimension = "dist"
            buildConfigField("boolean", "DEBUG_TOOLS", "false")
            buildConfigField("boolean", "REQUIRE_CONSENT", "true")
            // Sideloaded beta expiry: 2027-02-15T00:00:00Z (moved a month on with beta7, 24 Dec 2026; the date is also in
            // strings.xml, status_beta_expired_body). Set 0L for paid release.
            buildConfigField("long", "BETA_EXPIRY_EPOCH_MS", "1802649600000L")
            // Opt-in aggregated daily metrics (spec 6.2.8): INTERNET only for this (src/play/AndroidManifest.xml).
            buildConfigField("boolean", "METRICS_ENABLED", "true")
            buildConfigField("String", "METRICS_URL", quoted(metricsValue("metricsUrl")))
            buildConfigField("String", "METRICS_KEY", quoted(metricsValue("metricsKey")))
        }
    }

    sourceSets {
        getByName("play").java.srcDir("src/noCollector/java")
    }

    signingConfigs {
        create("upload") {
            val store = signingValue("storeFile", "UPLOAD_STORE_FILE")
            if (store != null) {
                storeFile = file(store)
                storePassword = signingValue("storePassword", "UPLOAD_STORE_PASSWORD")
                keyAlias = signingValue("keyAlias", "UPLOAD_KEY_ALIAS")
                keyPassword = signingValue("keyPassword", "UPLOAD_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            // R8 stays off until the release build is checked on a phone (LiteRT uses JNI). To try it:
            // ./gradlew bundlePlayRelease -PminifyRelease=true (rules: proguard-rules.pro).
            isMinifyEnabled = providers.gradleProperty("minifyRelease").orNull == "true"
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            // x86_64 LiteRT libs are 4 KB aligned and would fail Play's 16 KB page-size check.
            // Debug builds keep every ABI for the emulator.
            ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a") }
            val upload = signingConfigs.getByName("upload")
            signingConfig = if (upload.storeFile != null) upload else null
        }
    }

    buildFeatures {
        buildConfig = true
        compose = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    // The model is loaded with a memory map, so it must stay uncompressed in the APK.
    androidResources {
        noCompress += "tflite"
        // Hebrew is the default (values/); each values-xx folder added later shows up in
        // Android's per-app language setting automatically (res/resources.properties).
        generateLocaleConfig = true
    }
}

dependencies {
    implementation("com.google.ai.edge.litert:litert:1.4.2")
    implementation("com.google.ai.edge.litert:litert-gpu:1.4.2")
    implementation("com.google.ai.edge.litert:litert-gpu-api:1.4.2")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    implementation("com.google.android.material:material:1.12.0")   // Material 3 views (+ appcompat)
    // Compose UI (docs/design/compose-refactor-plan.md). The accessibility overlay stays plain Views.
    val composeBom = platform("androidx.compose:compose-bom:2025.05.01")
    implementation(composeBom)
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.0")
    debugImplementation("androidx.compose.ui:ui-tooling")
    testImplementation("junit:junit:4.13.2")
}
