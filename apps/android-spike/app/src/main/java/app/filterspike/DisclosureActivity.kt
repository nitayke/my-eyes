package app.filterspike

import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity

/**
 * Prominent disclosure (Play User Data policy for the AccessibilityService API, spec 8.4.2).
 * Shown in the app, before the user is sent to accessibility settings, and requires an explicit
 * "agree". Declining keeps the service idle. The text is the `disclosure_*` strings, in full.
 */
class DisclosureActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val prefs = Prefs(this)
        setContentView(R.layout.activity_disclosure)
        val root = findViewById<View>(R.id.root)
        Ui.padForSystemBars(root)
        Ui.applyLanguageDirection(root)

        val sections = findViewById<LinearLayout>(R.id.sections)
        val inflater = LayoutInflater.from(this)
        listOf(
            Triple(R.string.disclosure_collect_title, R.string.disclosure_collect_body, R.drawable.ic_phone),
            Triple(R.string.disclosure_use_title, R.string.disclosure_use_body, R.drawable.ic_chip),
            Triple(R.string.disclosure_not_title, R.string.disclosure_not_body, R.drawable.ic_lock),
            Triple(R.string.disclosure_off_title, R.string.disclosure_off_body, R.drawable.ic_power),
        ).forEach { (t, b, icon) ->
            val card = inflater.inflate(R.layout.item_disclosure, sections, false)
            card.findViewById<TextView>(R.id.title).setText(t)
            card.findViewById<TextView>(R.id.body).setText(b)
            card.findViewById<ImageView>(R.id.icon).setImageResource(icon)
            // "What does not happen" is the promise: the one card in the accent colour.
            if (t == R.string.disclosure_not_title) {
                card.setBackgroundResource(R.drawable.bg_card_accent)
                card.findViewById<ImageView>(R.id.icon).setBackgroundResource(R.drawable.bg_icon_chip_accent)
                card.findViewById<TextView>(R.id.body).setTextColor(getColor(R.color.on_accent_soft))
            }
            sections.addView(card)
        }
        if (savedInstanceState == null) {
            Motion.stagger(sections, stepMs = 80)
            Motion.stagger(findViewById(R.id.buttons), startMs = 450)
        }

        findViewById<View>(R.id.agree).setOnClickListener {
            prefs.consented = true
            // The service may already be on (switched on in Settings first): start it now.
            FilterService.instance?.onConsentChanged()
            Ui.openAccessibilitySettings(this)
            finish()
        }
        findViewById<View>(R.id.decline).setOnClickListener { finish() }
    }
}
