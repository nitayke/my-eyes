package app.filterspike

import android.app.Activity
import android.content.Intent
import android.os.Build
import android.os.Bundle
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

        title("מאתר תמונות")
        col.addView(radio(RegionFinder.entries.map { it.name }, prefs.regionFinder.ordinal,
            listOf("כללי צבע (הישן)", "מודל תאים (CellNet)", "איחוד: שניהם")) {
            prefs.regionFinder = RegionFinder.entries[it]
        })

        title("רמת סינון")
        col.addView(radio(listOf("1", "2", "3", "4"), prefs.modestyLevel - 1,
            listOf("1", "2", "3", "4")) { prefs.modestyLevel = it + 1 })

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

        setContentView(ScrollView(this).apply { addView(col); Ui.padForSystemBars(this) })
    }

    override fun onResume() {
        super.onResume()
        refresh()
    }

    private fun refresh() {
        val wm = getSystemService(WindowManager::class.java)
        val blur = Build.VERSION.SDK_INT >= 31 && wm.isCrossWindowBlurEnabled
        val modelOk = runCatching { assets.openFd(Modesty.MODEL_ASSET).close() }.isSuccess
        status.text = buildString {
            appendLine("שירות נגישות: ${if (FilterService.instance != null) "פעיל" else "כבוי"}")
            appendLine("Android API ${Build.VERSION.SDK_INT} · ${Build.MANUFACTURER} ${Build.MODEL}")
            appendLine("צילום חלון בלבד (API 34+): ${if (Build.VERSION.SDK_INT >= 34) "זמין" else "לא זמין"}")
            appendLine("טשטוש חלונות (blur-behind): ${if (blur) "זמין" else "לא זמין (גוון מט)"}")
            appendLine("מודל: ${if (modelOk) "נמצא" else "חסר! הרץ את ml/export_tflite.py"}")
            appendLine("גרסה: ${BuildConfig.APPLICATION_ID} ${BuildConfig.VERSION_NAME}")
            Metrics.filePath?.let { append("קובץ מדידות: $it") }
        }
        stats.text = Metrics.summary()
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
