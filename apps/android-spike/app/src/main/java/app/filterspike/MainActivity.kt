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

        title("רמת סינון")
        col.addView(radio(Level.entries.map { it.name }, prefs.level.ordinal,
            listOf("בסיסי", "מאוזן")) { prefs.level = Level.entries[it] })

        col.addView(CheckBox(this).apply {
            text = "הצג שם מחלקה וציון על המלבנים"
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

        setContentView(ScrollView(this).apply { addView(col) })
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
            Metrics.filePath?.let { append("קובץ מדידות: $it") }
        }
        stats.text = Metrics.summary()
    }

    /** Times the detector on 2 synthetic tiles, without the capture path. */
    private fun benchmark() {
        stats.text = "מריץ…"
        Thread {
            val text = runCatching {
                Detector(this).use { det ->
                    val bmp = Bitmap.createBitmap(1080, 2200, Bitmap.Config.ARGB_8888)
                    val px = IntArray(bmp.width * bmp.height) { Random.nextInt() or (0xFF shl 24) }
                    bmp.setPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
                    val tiles = listOf(Rect(0, 0, 1080, 1276), Rect(0, 924, 1080, 2200))
                    repeat(3) { tiles.forEach { det.detect(bmp, it) } }   // warm-up
                    val runs = 20
                    val t0 = SystemClock.uptimeMillis()
                    repeat(runs) { tiles.forEach { det.detect(bmp, it) } }
                    val per = (SystemClock.uptimeMillis() - t0) / runs.toDouble()
                    "בנצ'מרק: ${"%.1f".format(per)}ms לשני אריחים (ממוצע של $runs)\n${det.shapeInfo}"
                }
            }.getOrElse { "בנצ'מרק נכשל: ${it.message}" }
            runOnUiThread { stats.text = text + "\n\n" + Metrics.summary() }
        }.start()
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
