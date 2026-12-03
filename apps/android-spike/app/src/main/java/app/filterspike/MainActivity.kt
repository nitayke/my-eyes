package app.filterspike

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Rect
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.provider.Settings
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.TextView
import kotlin.random.Random

/** Plain-View control panel for the spike: status, settings, measurements. */
class MainActivity : Activity() {

    private lateinit var prefs: Prefs
    private lateinit var status: TextView
    private lateinit var stats: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = Prefs(this)
        Metrics.init(this)

        val pad = Overlay.dp(this, 16)
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad * 2, pad, pad)
        }
        fun title(t: String) = col.addView(TextView(this).apply {
            text = t; textSize = 18f; setPadding(0, pad, 0, pad / 3)
        })

        title("מצב")
        status = TextView(this).also(col::addView)
        col.addView(Button(this).apply {
            text = "פתח הגדרות נגישות"
            setOnClickListener { startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) }
        })

        title("כיסוי בתנועה")
        col.addView(radio(VeilMode.entries.map { it.name }, prefs.veilMode.ordinal,
            listOf("כבוי", "חכם", "תמיד")) { prefs.veilMode = VeilMode.entries[it] })

        title("שיטת צילום")
        col.addView(radio(CaptureMode.entries.map { it.name }, prefs.captureMode.ordinal,
            listOf("אוטומטי (חלון האפליקציה ב-Android 14+)", "תמיד המסך כולו (להשוואה)")) {
            prefs.captureMode = CaptureMode.entries[it]
        })

        title("אזורי סריקה")
        col.addView(radio(TilingMode.entries.map { it.name }, prefs.tiling.ordinal,
            listOf("רק אזורי תמונה (לפי מרקם)", "כל המסך ב-2 אריחים (להשוואה)")) {
            prefs.tiling = TilingMode.entries[it]
        })

        title("רמת סינון")
        col.addView(radio(Level.entries.map { it.name }, prefs.level.ordinal,
            listOf("בסיסי", "מאוזן")) { prefs.level = Level.entries[it] })
        col.addView(radio(listOf("0", "1", "2", "3", "4"), prefs.modestyLevel.coerceIn(0, 4),
            listOf("צניעות: כבוי", "1", "2", "3", "4")) { prefs.modestyLevel = it })

        col.addView(CheckBox(this).apply {
            text = "דיבאג: שמות מחלקות על המלבנים ומסגרת סביב אזורי תמונה"
            isChecked = prefs.debugLabels
            setOnCheckedChangeListener { _, v -> prefs.debugLabels = v }
        })
        col.addView(CheckBox(this).apply {
            text = "זיהוי מגע מוקדם (ACTION_OUTSIDE)"
            isChecked = prefs.touchTrigger
            setOnCheckedChangeListener { _, v -> prefs.touchTrigger = v }
        })

        title("מדידות")
        stats = TextView(this).apply { setTextIsSelectable(true) }.also(col::addView)
        val row = LinearLayout(this).also(col::addView)
        row.addView(Button(this).apply { text = "רענן"; setOnClickListener { refresh() } })
        row.addView(Button(this).apply { text = "אפס"; setOnClickListener { Metrics.reset(); refresh() } })
        row.addView(Button(this).apply { text = "בנצ'מרק מודל"; setOnClickListener { benchmark() } })

        setContentView(ScrollView(this).apply { addView(col); Ui.padForSystemBars(this) })
    }

    override fun onResume() {
        super.onResume()
        refresh()
    }

    private fun refresh() {
        val wm = getSystemService(WindowManager::class.java)
        val blur = Build.VERSION.SDK_INT >= 31 && wm.isCrossWindowBlurEnabled
        val modelOk = runCatching { assets.openFd(Detector.MODEL_ASSET).close() }.isSuccess
        status.text = buildString {
            appendLine("שירות נגישות: ${if (FilterService.instance != null) "פעיל" else "כבוי"}")
            appendLine("Android API ${Build.VERSION.SDK_INT} · ${Build.MANUFACTURER} ${Build.MODEL}")
            appendLine("צילום חלון בלבד (API 34+): ${if (Build.VERSION.SDK_INT >= 34) "זמין" else "לא זמין"}")
            appendLine("טשטוש חלונות (blur-behind): ${if (blur) "זמין" else "לא זמין (גוון מט)"}")
            appendLine("מודל: ${if (modelOk) "נמצא" else "חסר! הרץ את tools/convert_nudenet.py"}")
            appendLine("גרסה: ${BuildConfig.APPLICATION_ID} ${BuildConfig.VERSION_NAME}")
            Metrics.filePath?.let { append("קובץ מדידות: $it") }
        }
        stats.text = Metrics.summary()
    }

    /**
     * Times the detector on 2 synthetic tiles, without the capture path, across several
     * configurations, and splits each run into preprocessing / interpreter / decode.
     * Results also go to logcat (tag FilterSpike).
     */
    private fun benchmark() {
        stats.text = "מריץ… (כדקה)"
        Thread {
            val bmp = Bitmap.createBitmap(1080, 2200, Bitmap.Config.ARGB_8888)
            val px = IntArray(bmp.width * bmp.height) { Random.nextInt() or (0xFF shl 24) }
            bmp.setPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
            val tiles = listOf(Rect(0, 0, 1080, 1276), Rect(0, 924, 1080, 2200))

            data class Cfg(val name: String, val asset: String, val threads: Int, val xnn: Boolean, val gpu: Boolean = false)
            val hasFp32 = runCatching { assets.openFd(FP32_ASSET).close() }.isSuccess
            val configs = buildList {
                add(Cfg("fp16 xnn 4t", Detector.MODEL_ASSET, 4, true))
                add(Cfg("fp16 xnn 1t", Detector.MODEL_ASSET, 1, true))
                add(Cfg("fp16 cpu 1t", Detector.MODEL_ASSET, 1, false))
                add(Cfg("fp16 cpu 4t", Detector.MODEL_ASSET, 4, false))
                add(Cfg("fp16 cpu 8t", Detector.MODEL_ASSET, 8, false))
                add(Cfg("fp16 gpu", Detector.MODEL_ASSET, 4, false, gpu = true))
                if (hasFp32) {
                    add(Cfg("fp32 xnn 4t", FP32_ASSET, 4, true))
                    add(Cfg("fp32 cpu 4t", FP32_ASSET, 4, false))
                    add(Cfg("fp32 gpu", FP32_ASSET, 4, false, gpu = true))
                }
            }

            val sb = StringBuilder("בנצ'מרק (ms לשני אריחים: סה\"כ = ציור + המרה + מודל + פענוח)\n")
            for (c in configs) {
                val line = runCatching {
                    Detector(this, c.asset, c.threads, c.xnn, c.gpu).use { det ->
                        repeat(3) { tiles.forEach { det.detect(bmp, it) } }   // warm-up
                        val runs = 10
                        var draw = 0L; var pre = 0L; var inv = 0L; var post = 0L
                        val t0 = SystemClock.elapsedRealtimeNanos()
                        repeat(runs) {
                            tiles.forEach {
                                det.detect(bmp, it)
                                draw += det.lastDrawNs; pre += det.lastPreNs
                                inv += det.lastInvokeNs; post += det.lastPostNs
                            }
                        }
                        val total = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6 / runs
                        fun ms(ns: Long) = "%.0f".format(ns / 1e6 / runs)
                        "${c.name}: ${"%.0f".format(total)} = ${ms(draw)} + ${ms(pre - draw)} + ${ms(inv)} + ${ms(post)}"
                    }
                }.getOrElse { "${c.name}: נכשל (${it.message})" }
                android.util.Log.i("FilterSpike", "bench $line")
                sb.appendLine(line)
                runOnUiThread { stats.text = sb.toString() }
            }
            runOnUiThread { stats.text = sb.toString() + "\n" + Metrics.summary() }
        }.start()
    }

    companion object {
        /** Optional float32 export, copied in by hand for comparison (gitignored). */
        const val FP32_ASSET = "nudenet_320n_fp32.tflite"
    }

    private fun radio(ids: List<String>, checked: Int, labels: List<String>, onPick: (Int) -> Unit): View =
        RadioGroup(this).apply {
            labels.forEachIndexed { i, l ->
                addView(RadioButton(this@MainActivity).apply { id = View.generateViewId(); text = l; tag = ids[i] })
            }
            check(getChildAt(checked).id)
            setOnCheckedChangeListener { g, id -> onPick(g.indexOfChild(g.findViewById(id))) }
        }
}
