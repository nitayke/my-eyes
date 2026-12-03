package app.filterspike

import android.os.Bundle
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity

/**
 * Prominent disclosure (Play User Data policy for the AccessibilityService API, spec 8.4.2).
 * Shown in the app, before the user is sent to accessibility settings, and requires an explicit
 * "agree". Declining keeps the service idle. The text is the `disclosure_*` strings.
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
        listOf(
            R.string.disclosure_collect_title to R.string.disclosure_collect_body,
            R.string.disclosure_use_title to R.string.disclosure_use_body,
            R.string.disclosure_not_title to R.string.disclosure_not_body,
            R.string.disclosure_off_title to R.string.disclosure_off_body,
        ).forEach { (t, b) ->
            sections.addView(TextView(this, null, 0, R.style.SectionTitle).apply {
                setText(t)
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply { topMargin = Overlay.dp(context, 22); bottomMargin = Overlay.dp(context, 6) }
            })
            sections.addView(TextView(this, null, 0, R.style.Body).apply { setText(b) })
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
