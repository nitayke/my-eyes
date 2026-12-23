package app.filterspike

import android.app.Activity
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import com.google.android.material.button.MaterialButton
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipGroup
import kotlin.math.roundToInt

/**
 * One error report (collector flavor, spec 6.2.7). Opened from the notification's "missed" / "covered for nothing"
 * actions. Shows the last frame of the app the user was in, as they saw it; the user picks the photo and says what
 * it shows. Nothing is saved before "save", and a photo that may show nudity is never saved (metadata only).
 */
class ReportActivity : Activity() {

    private var frame: ReportFrame? = null
    private lateinit var view: ReportFrameView
    private lateinit var chips: ChipGroup
    private lateinit var save: MaterialButton
    private lateinit var peek: MaterialButton
    private lateinit var note: TextView
    private var missMode = true
    private var busy = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        missMode = intent.getStringExtra(EXTRA_KIND) != KIND_FP
        ReportBuffer.paused = true
        FilterService.instance?.pauseForReport()
        val dp = resources.displayMetrics.density
        fun px(v: Int) = (v * dp).roundToInt()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(getColor(R.color.bg))
            setPadding(px(16), px(12), px(16), px(12))
        }
        setContentView(root)
        Ui.padForSystemBars(root)
        Ui.applyLanguageDirection(root)

        fun text(s: CharSequence, style: Int, muted: Boolean = false) = TextView(this).apply {
            text = s; setTextAppearance(style); gravity = Gravity.START
            if (muted) setTextColor(getColor(R.color.ink_muted))
        }
        root.addView(text(getString(if (missMode) R.string.report_kind_fn else R.string.report_kind_fp), R.style.Text_Title))

        val f = ReportBuffer.fresh()
        frame = f
        if (f == null) {
            root.addView(text(getString(R.string.report_no_frame), R.style.Text_Item, muted = true).apply {
                setPadding(0, px(12), 0, px(16))
            })
            root.addView(MaterialButton(this).apply { setText(R.string.ok); setOnClickListener { finish() } })
            return
        }
        root.addView(text(getString(if (missMode) R.string.report_hint_fn else R.string.report_hint_fp),
            R.style.Text_Item, muted = true).apply { setPadding(0, px(4), 0, px(8)) })

        view = ReportFrameView(this, f, missMode).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            onPick = { onPicked() }
        }
        root.addView(view)

        peek = MaterialButton(this, null, com.google.android.material.R.attr.borderlessButtonStyle).apply {
            setText(R.string.report_peek)
            visibility = View.GONE
            setOnClickListener { view.peek = !view.peek; setText(if (view.peek) R.string.report_unpeek else R.string.report_peek) }
        }
        root.addView(peek)

        root.addView(text(getString(if (missMode) R.string.report_what_fn else R.string.report_what_fp),
            R.style.Text_Item).apply { setPadding(0, px(4), 0, 0) })
        chips = ChipGroup(this).apply { isSingleSelection = true; isSelectionRequired = true }
        // The picked category must stand out: accent fill when checked (the theme's default was barely visible).
        fun states(on: Int, off: Int) = android.content.res.ColorStateList(
            arrayOf(intArrayOf(android.R.attr.state_checked), intArrayOf()), intArrayOf(getColor(on), getColor(off)))
        for ((code, label) in if (missMode) CATEGORIES_FN else CATEGORIES_FP) {
            chips.addView(Chip(this).apply {
                setText(label); tag = code; isCheckable = true; isCheckedIconVisible = false
                id = View.generateViewId()
                chipBackgroundColor = states(R.color.accent, R.color.surface)
                setTextColor(states(R.color.on_accent, R.color.ink))
            })
        }
        chips.setOnCheckedStateChangeListener { _, _ -> updateState() }
        root.addView(chips)

        note = text("", R.style.Text_Item, muted = true).apply { visibility = View.GONE }
        root.addView(note)

        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.END }
        save = MaterialButton(this).apply { setText(R.string.report_save); isEnabled = false; setOnClickListener { onSave() } }
        row.addView(MaterialButton(this, null, com.google.android.material.R.attr.borderlessButtonStyle).apply {
            setText(R.string.report_cancel); setOnClickListener { finish() }
        })
        row.addView(save)
        root.addView(row)
    }

    private fun category(): String? = chips.findViewById<Chip>(chips.checkedChipId)?.tag as? String

    private fun pickedRegion(): FrameRegion? = view.picked?.takeIf { it >= 0 }?.let { frame!!.regions[it] }

    private fun onPicked() {
        val r = pickedRegion()
        val f = frame!!
        // Peeking under a cover is offered only below the nudity gate (never for a suspected nude photo).
        val canPeek = !missMode && r != null && r.covered && r.scores != null && r.scores.nude < f.nudeGate
        peek.visibility = if (canPeek) View.VISIBLE else View.GONE
        peek.setText(R.string.report_peek)
        updateState()
    }

    private fun updateState() {
        save.isEnabled = !busy && view.picked != null && category() != null
        val r = pickedRegion()
        val suspect = category() == "nude" || (r?.scores != null && r.scores.nude >= frame!!.nudeGate)
        note.visibility = if (suspect) View.VISIBLE else View.GONE
        note.setText(R.string.report_nude_suspect_note)
    }

    private fun onSave() {
        val f = frame ?: return
        val box = view.pickedRect() ?: return
        val cat = category() ?: return
        val region = pickedRegion()
        busy = true; updateState()
        fun finishWith(scores: Modesty.Scores?) {
            // Suspected nudity is uploaded too (user, 23 Dec 2026): the ingest runs the child gate before the image
            // reaches the PC's disk. Without a score we cannot tell, so such a report stays without an image.
            val reason = if (scores == null) "no_score" else null
            ReportStore.save(this, f, if (missMode) "fn" else "fp", cat, box, scores,
                covered = region?.covered ?: false, drawnByUser = region == null,
                withImage = reason == null, noImageReason = reason)
            ReportUploader.enqueue(this)
            Toast.makeText(this, if (reason == null) R.string.report_saved else R.string.report_saved_no_image,
                Toast.LENGTH_SHORT).show()
            finish()
        }
        val known = region?.scores
        val service = FilterService.instance
        when {
            known != null -> finishWith(known)
            service == null -> finishWith(null)
            // A box the app never scored (the user's own box, an unclassified photo): score it now, for the gate.
            else -> service.classifyForReport(f.bmp, box) { finishWith(it) }
        }
    }

    override fun onDestroy() {
        ReportBuffer.paused = false
        FilterService.instance?.resumeAfterReport()
        super.onDestroy()
    }

    private val CATEGORIES_FN get() = listOf(
        "nude" to getString(R.string.report_cat_nude),
        "reveal" to getString(R.string.report_cat_reveal),
        "casual" to getString(R.string.report_cat_casual),
        "woman" to getString(R.string.report_cat_woman),
        "man" to getString(R.string.report_cat_man),
    )
    private val CATEGORIES_FP get() = listOf(
        "no_person" to getString(R.string.report_cat_no_person),
        "modest" to getString(R.string.report_cat_modest),
        "man_dressed" to getString(R.string.report_cat_man_dressed),
        "drawing" to getString(R.string.report_cat_drawing),
        "other" to getString(R.string.report_cat_other),
    )

    companion object {
        const val EXTRA_KIND = "kind"
        const val KIND_FN = "fn"
        const val KIND_FP = "fp"
    }
}
