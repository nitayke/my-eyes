package app.filterspike

import android.content.Intent
import android.content.res.ColorStateList
import android.net.Uri
import android.os.Bundle
import android.text.BidiFormatter
import android.view.LayoutInflater
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.card.MaterialCardView
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.materialswitch.MaterialSwitch

/**
 * Launcher screen of the beta: status, the way into the disclosure + accessibility settings,
 * filter settings, privacy and licenses. Views + Material 3 (layout `activity_home`); the
 * Compose app comes later (spec 3.3.1). All text comes from string resources, so a new
 * language is only a values-xx folder. The spike flavor adds a link to the old measurement
 * panel ([MainActivity]).
 */
class HomeActivity : AppCompatActivity() {

    private lateinit var prefs: Prefs
    private val levelCards = mutableListOf<MaterialCardView>()
    private val firstLevel = if (BuildConfig.DEBUG_TOOLS) 0 else 1

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = Prefs(this)
        setContentView(R.layout.activity_home)
        val root = findViewById<View>(R.id.root)
        Ui.padForSystemBars(root)
        Ui.applyLanguageDirection(root)

        buildLevels()
        findViewById<MaterialSwitch>(R.id.blockMen).apply {
            isChecked = prefs.blockMen
            setOnCheckedChangeListener { _, v -> prefs.blockMen = v }
        }
        findViewById<MaterialSwitch>(R.id.blurCovers).apply {
            isChecked = prefs.blurCovers
            setOnCheckedChangeListener { _, v -> prefs.blurCovers = v }
        }
        findViewById<MaterialSwitch>(R.id.autoSkip).apply {
            isChecked = prefs.autoSkip
            setOnCheckedChangeListener { _, v -> prefs.autoSkip = v }
        }

        val veilIds = listOf(R.id.veilOff, R.id.veilSmart, R.id.veilAlways)
        val veilNotes = listOf(R.string.veil_note_off, R.string.veil_note_smart, R.string.veil_note_always)
        val veilNote = findViewById<TextView>(R.id.veilNote)
        findViewById<MaterialButtonToggleGroup>(R.id.veil).apply {
            check(veilIds[prefs.veilMode.ordinal])
            veilNote.setText(veilNotes[prefs.veilMode.ordinal])
            addOnButtonCheckedListener { _, id, checked ->
                if (!checked) return@addOnButtonCheckedListener
                val i = veilIds.indexOf(id)
                prefs.veilMode = VeilMode.entries[i]
                veilNote.setText(veilNotes[i])
            }
        }

        findViewById<View>(R.id.batteryAction).setOnClickListener {
            Ui.openBatterySettings(this)
        }
        findViewById<View>(R.id.privacyPolicy).apply {
            visibility = if (PRIVACY_POLICY_URL.isEmpty()) View.GONE else View.VISIBLE
            setOnClickListener {
                runCatching { startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(PRIVACY_POLICY_URL))) }
            }
        }
        findViewById<View>(R.id.withdraw).setOnClickListener {
            prefs.consented = false
            FilterService.instance?.onConsentChanged()
            refresh()
        }
        findViewById<View>(R.id.licenses).setOnClickListener {
            MaterialAlertDialogBuilder(this)
                .setTitle(R.string.home_licenses_title)
                .setMessage(R.string.home_licenses_note)
                .setPositiveButton(R.string.ok, null)
                .show()
        }
        findViewById<View>(R.id.spikePanel).apply {
            visibility = if (BuildConfig.DEBUG_TOOLS) View.VISIBLE else View.GONE
            setOnClickListener { startActivity(Intent(this@HomeActivity, MainActivity::class.java)) }
        }
        // Isolate the Latin version string so it doesn't reorder inside the RTL sentence.
        findViewById<TextView>(R.id.version).text = getString(R.string.home_version,
            BidiFormatter.getInstance().unicodeWrap(BuildConfig.VERSION_NAME))
    }

    override fun onResume() {
        super.onResume()
        if (prefs.consented) FilterService.instance?.onConsentChanged()
        refresh()
    }

    private fun buildLevels() {
        val titles = listOf(R.string.level_0_title, R.string.level_1_title, R.string.level_2_title,
            R.string.level_3_title, R.string.level_4_title)
        val descs = listOf(R.string.level_0_desc, R.string.level_1_desc, R.string.level_2_desc,
            R.string.level_3_desc, R.string.level_4_desc)
        val box = findViewById<LinearLayout>(R.id.levels)
        val inflater = LayoutInflater.from(this)
        for (level in firstLevel..4) {
            val card = inflater.inflate(R.layout.item_level, box, false) as MaterialCardView
            card.findViewById<TextView>(R.id.num).text = level.toString()
            card.findViewById<TextView>(R.id.title).setText(titles[level])
            card.findViewById<TextView>(R.id.desc).setText(descs[level])
            if (level == 2) card.findViewById<View>(R.id.tag).visibility = View.VISIBLE
            card.setOnClickListener {
                prefs.modestyLevel = level
                showLevel(level)
            }
            box.addView(card)
            levelCards += card
        }
        showLevel(prefs.modestyLevel)
    }

    private fun showLevel(level: Int) {
        val accent = getColor(R.color.accent)
        levelCards.forEachIndexed { i, card ->
            val on = i + firstLevel == level
            card.strokeColor = if (on) accent else getColor(R.color.line)
            card.strokeWidth = Overlay.dp(this, if (on) 2 else 1)
            card.setCardBackgroundColor(getColor(if (on) R.color.accent_soft else R.color.surface))
            card.isSelected = on
        }
    }

    private fun refresh() {
        val title = findViewById<TextView>(R.id.statusTitle)
        val body = findViewById<TextView>(R.id.statusBody)
        val dot = findViewById<View>(R.id.statusDot)
        val action = findViewById<MaterialButton>(R.id.action)
        val dotColor: Int
        when {
            !prefs.consented -> {
                title.setText(R.string.status_no_consent_title)
                body.setText(R.string.status_no_consent)
                action.setText(R.string.action_enable)
                action.setOnClickListener { startActivity(Intent(this, DisclosureActivity::class.java)) }
                dotColor = R.color.status_off
                filled(action, true)
            }
            !Ui.isServiceEnabled(this) -> {
                title.setText(R.string.status_service_off_title)
                body.text = getString(R.string.enable_steps, getString(R.string.service_label))
                action.setText(R.string.action_open_settings)
                action.setOnClickListener { Ui.openAccessibilitySettings(this) }
                dotColor = R.color.status_wait
                filled(action, true)
            }
            FilterService.instance == null -> {
                title.setText(R.string.status_service_killed_title)
                body.text = getString(R.string.status_service_killed, getString(R.string.service_label))
                action.setText(R.string.action_restart_service)
                action.setOnClickListener { Ui.openAccessibilitySettings(this) }
                dotColor = R.color.status_off
                filled(action, true)
            }
            else -> {
                title.setText(R.string.status_on_title)
                body.setText(R.string.status_on)
                action.setText(R.string.action_turn_off)
                action.setOnClickListener { Ui.openAccessibilitySettings(this) }
                dotColor = R.color.accent
                filled(action, false)
            }
        }
        dot.backgroundTintList = ColorStateList.valueOf(getColor(dotColor))
        findViewById<View>(R.id.batteryCard).visibility =
            if (!Ui.isIgnoringBatteryOptimizations(this)) View.VISIBLE else View.GONE
        findViewById<View>(R.id.withdraw).visibility =
            if (BuildConfig.REQUIRE_CONSENT && prefs.consented) View.VISIBLE else View.GONE
    }

    /** Primary action while setup is incomplete; a quiet outlined button once filtering runs. */
    private fun filled(b: MaterialButton, primary: Boolean) {
        if (primary) {
            b.backgroundTintList = ColorStateList.valueOf(getColor(R.color.accent))
            b.setTextColor(getColor(R.color.on_accent))
            b.strokeWidth = 0
        } else {
            b.backgroundTintList = ColorStateList.valueOf(getColor(android.R.color.transparent))
            b.setTextColor(getColor(R.color.accent))
            b.strokeColor = ColorStateList.valueOf(getColor(R.color.line))
            b.strokeWidth = Overlay.dp(this, 1)
        }
    }

    companion object {
        /** Public URL of docs/play/privacy-policy (set once it is hosted). Empty hides the link. */
        const val PRIVACY_POLICY_URL = ""
    }
}
