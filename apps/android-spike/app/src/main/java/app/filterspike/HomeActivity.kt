package app.filterspike

import android.animation.ValueAnimator
import android.content.Intent
import android.content.SharedPreferences
import android.content.res.ColorStateList
import android.net.Uri
import android.os.Bundle
import android.text.BidiFormatter
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.view.animation.OvershootInterpolator
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.materialswitch.MaterialSwitch

/**
 * Launcher screen: the glowing orb with the filter's status, the setup steps while it is off,
 * today's numbers ([Stats]), level tiles, options, the scroll cover, privacy and licenses.
 * Views + Material 3; always dark. All text comes from string resources, so a new language is
 * only a values-xx folder. First launch opens [WelcomeActivity] on top. The spike flavor adds a
 * link to the old measurement panel ([MainActivity]).
 */
class HomeActivity : AppCompatActivity() {

    private lateinit var prefs: Prefs
    private lateinit var orb: OrbView
    private val levelTiles = mutableListOf<View>()
    private val firstLevel = 1
    /** The orb's grow-in and the staggered entrance, played once, after the welcome (if any). */
    private var introPending = true
    private var shownCovered = 0
    private var shownStreak = 0
    private val statsListener = SharedPreferences.OnSharedPreferenceChangeListener { _, _ ->
        runOnUiThread { showStats(animate = true) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = Prefs(this)
        setContentView(R.layout.activity_home)
        val root = findViewById<View>(R.id.root)
        Ui.padForSystemBars(root)
        Ui.applyLanguageDirection(root)
        orb = findViewById(R.id.orb)
        introPending = savedInstanceState == null

        buildLevels()
        option(R.id.optMen, R.drawable.ic_person, R.string.home_block_men, R.string.home_block_men_sub,
            prefs.blockMen) { prefs.blockMen = it }
        option(R.id.optBlur, R.drawable.ic_drop, R.string.home_blur_covers, R.string.home_blur_covers_sub,
            prefs.blurCovers) { prefs.blurCovers = it }
        option(R.id.optSkip, R.drawable.ic_skip, R.string.home_auto_skip, R.string.home_auto_skip_sub,
            prefs.autoSkip) { prefs.autoSkip = it }
        buildVeil()

        findViewById<View>(R.id.batteryAction).setOnClickListener { Ui.openBatterySettings(this) }
        findViewById<View>(R.id.privacyPolicy).apply {
            visibility = if (PRIVACY_POLICY_URL.isEmpty()) View.GONE else View.VISIBLE
            setOnClickListener {
                runCatching { startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(PRIVACY_POLICY_URL))) }
            }
        }
        findViewById<View>(R.id.turnOff).setOnClickListener { Ui.openAccessibilitySettings(this) }
        findViewById<View>(R.id.withdraw).setOnClickListener {
            prefs.consented = false
            FilterService.instance?.onConsentChanged()
            refresh(false)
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

        FlavorHooks.onHomeCreate(this, findViewById(R.id.column))

        if (introPending && !prefs.welcomeSeen) {
            startActivity(Intent(this, WelcomeActivity::class.java))
            @Suppress("DEPRECATION")
            overridePendingTransition(0, 0)
        }
    }

    override fun onResume() {
        super.onResume()
        if (prefs.consented) FilterService.instance?.onConsentChanged()
        val intro = introPending && prefs.welcomeSeen
        if (intro) introPending = false
        refresh(intro)
        Stats.prefs(this).registerOnSharedPreferenceChangeListener(statsListener)
        showStats(animate = true)
        if (intro) Motion.stagger(findViewById(R.id.column), startMs = 120, stepMs = 70)
        FlavorHooks.onHomeResume(this)
    }

    override fun onPause() {
        super.onPause()
        Stats.prefs(this).unregisterOnSharedPreferenceChangeListener(statsListener)
    }

    // ---- Today ----

    private fun showStats(animate: Boolean) {
        val covered = Stats.coveredToday(this)
        val streak = Stats.streak(this)
        val first = shownCovered == 0 && shownStreak == 0
        if (covered != shownCovered || first)
            Motion.countUp(findViewById(R.id.statCovered), if (animate) shownCovered else covered, covered,
                delayMs = if (first) 600 else 0)
        if (streak != shownStreak || first)
            Motion.countUp(findViewById(R.id.statStreak), if (animate) shownStreak else streak, streak,
                delayMs = if (first) 700 else 0)
        shownCovered = covered
        shownStreak = streak
    }

    // ---- Level tiles ----

    private fun buildLevels() {
        val titles = listOf(0, R.string.level_1_title, R.string.level_2_title,
            R.string.level_3_title, R.string.level_4_title)
        val descs = listOf(0, R.string.level_1_desc, R.string.level_2_desc,
            R.string.level_3_desc, R.string.level_4_desc)
        val box = findViewById<LinearLayout>(R.id.levels)
        val inflater = LayoutInflater.from(this)
        val gap = Overlay.dp(this, 12)
        var row: LinearLayout? = null
        for (level in firstLevel..4) {
            if ((level - firstLevel) % 2 == 0) {
                row = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    isBaselineAligned = false
                    clipChildren = false
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT).apply { if (level > firstLevel) topMargin = gap }
                }
                box.addView(row)
            }
            val tile = inflater.inflate(R.layout.item_level, row, false)
            tile.findViewById<TextView>(R.id.num).text = level.toString()
            tile.findViewById<TextView>(R.id.title).setText(titles[level])
            tile.findViewById<TextView>(R.id.desc).setText(descs[level])
            if (level == 2) tile.findViewById<View>(R.id.tag).visibility = View.VISIBLE
            tile.clipToOutline = true
            if ((level - firstLevel) % 2 == 1)
                (tile.layoutParams as LinearLayout.LayoutParams).marginStart = gap
            tile.setOnClickListener {
                if (prefs.modestyLevel == level) return@setOnClickListener
                prefs.modestyLevel = level
                it.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                bounce(it)
                showLevel(level)
                refreshStatusLine()
            }
            row!!.addView(tile)
            levelTiles += tile
        }
        showLevel(prefs.modestyLevel)
    }

    private fun showLevel(level: Int) {
        val glow = getColor(R.color.accent)
        levelTiles.forEachIndexed { i, tile ->
            val on = i + firstLevel == level
            tile.isSelected = on
            tile.setBackgroundResource(if (on) R.drawable.bg_tile_selected else R.drawable.bg_tile)
            tile.outlineSpotShadowColor = glow
            tile.outlineAmbientShadowColor = glow
            tile.animate().translationZ(if (on) Overlay.dp(this, 10).toFloat() else 0f)
                .setDuration(350).setInterpolator(Motion.EASE).start()
            tile.findViewById<TextView>(R.id.num).apply {
                setBackgroundResource(if (on) R.drawable.bg_badge_on else R.drawable.bg_badge)
                setTextColor(getColor(if (on) R.color.on_accent else R.color.ink))
            }
        }
    }

    private fun bounce(v: View) {
        if (!Motion.enabled) return
        v.animate().scaleX(0.95f).scaleY(0.95f).setDuration(90).withEndAction {
            v.animate().scaleX(1f).scaleY(1f).setDuration(380).setInterpolator(OvershootInterpolator(3f)).start()
        }.start()
    }

    // ---- Options ----

    private fun option(rowId: Int, icon: Int, title: Int, sub: Int, value: Boolean, set: (Boolean) -> Unit) {
        val row = findViewById<View>(rowId)
        row.findViewById<ImageView>(R.id.icon).setImageResource(icon)
        row.findViewById<TextView>(R.id.title).setText(title)
        row.findViewById<TextView>(R.id.sub).setText(sub)
        val sw = row.findViewById<MaterialSwitch>(R.id.toggle)
        sw.isChecked = value
        sw.contentDescription = getString(title)
        sw.setOnCheckedChangeListener { _, v -> set(v) }
        row.setOnClickListener { sw.toggle() }
    }

    // ---- Scroll cover: segmented pill ----

    private val veilIds = listOf(R.id.veilOff, R.id.veilSmart, R.id.veilAlways)
    private val veilNotes = listOf(R.string.veil_note_off, R.string.veil_note_smart, R.string.veil_note_always)

    private fun buildVeil() {
        val thumb = findViewById<View>(R.id.veilThumb)
        (thumb.layoutParams as FrameLayout.LayoutParams).gravity = Gravity.LEFT or Gravity.TOP
        veilIds.forEachIndexed { i, id ->
            findViewById<TextView>(id).setOnClickListener {
                if (prefs.veilMode.ordinal == i) return@setOnClickListener
                prefs.veilMode = VeilMode.entries[i]
                it.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                showVeil(animate = true)
            }
        }
        findViewById<View>(R.id.veilOptions).addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            showVeil(animate = false)
        }
        findViewById<TextView>(R.id.veilNote).setText(veilNotes[prefs.veilMode.ordinal])
    }

    private fun showVeil(animate: Boolean) {
        val i = prefs.veilMode.ordinal
        val target = findViewById<TextView>(veilIds[i])
        if (target.width == 0) return
        val thumb = findViewById<View>(R.id.veilThumb)
        if (thumb.layoutParams.width != target.width) {
            thumb.layoutParams.width = target.width
            thumb.requestLayout()
        }
        if (animate && Motion.enabled)
            thumb.animate().translationX(target.left.toFloat()).setDuration(420)
                .setInterpolator(OvershootInterpolator(0.9f)).start()
        else thumb.translationX = target.left.toFloat()
        veilIds.forEachIndexed { k, id ->
            val tv = findViewById<TextView>(id)
            tv.isSelected = k == i
            val to = getColor(if (k == i) R.color.on_pill else R.color.ink_muted)
            if (animate && Motion.enabled && tv.currentTextColor != to)
                ValueAnimator.ofArgb(tv.currentTextColor, to).apply {
                    duration = 260
                    addUpdateListener { a -> tv.setTextColor(a.animatedValue as Int) }
                    start()
                }
            else tv.setTextColor(to)
        }
        val note = findViewById<TextView>(R.id.veilNote)
        if (animate && Motion.enabled) {
            note.animate().alpha(0f).setDuration(120).withEndAction {
                note.setText(veilNotes[i])
                note.animate().alpha(1f).setDuration(220).start()
            }.start()
        } else note.setText(veilNotes[i])
    }

    // ---- Status ----

    private fun refreshStatusLine() {
        val titles = listOf(0, R.string.level_1_title, R.string.level_2_title,
            R.string.level_3_title, R.string.level_4_title)
        val level = prefs.modestyLevel
        findViewById<TextView>(R.id.statusLevel).text =
            getString(R.string.status_level, level, getString(titles[level]))
    }

    private fun refresh(intro: Boolean) {
        val title = findViewById<TextView>(R.id.statusTitle)
        val body = findViewById<TextView>(R.id.statusBody)
        val line = findViewById<View>(R.id.statusLine)
        val dot = findViewById<View>(R.id.statusDot)
        val steps = findViewById<View>(R.id.steps)
        val action = findViewById<MaterialButton>(R.id.action)
        val step2Sub = findViewById<TextView>(R.id.step2Sub)
        var running = false
        when {
            !prefs.consented -> {
                title.setText(R.string.status_no_consent_title)
                body.setText(R.string.setup_intro)
                action.setText(R.string.action_enable)
                action.setOnClickListener { startActivity(Intent(this, DisclosureActivity::class.java)) }
                step2Sub.setText(R.string.step_enable_sub)
                showSteps(current = 1)
            }
            !Ui.isServiceEnabled(this) -> {
                title.setText(R.string.status_service_off_title)
                body.setText(R.string.setup_intro)
                action.setText(R.string.action_open_settings)
                action.setOnClickListener { Ui.openAccessibilitySettings(this) }
                step2Sub.text = getString(R.string.enable_steps, getString(R.string.service_label))
                showSteps(current = 2)
            }
            FilterService.instance == null -> {
                title.setText(R.string.status_service_killed_title)
                body.text = getString(R.string.status_service_killed, getString(R.string.service_label))
                action.setText(R.string.action_restart_service)
                action.setOnClickListener { Ui.openAccessibilitySettings(this) }
                steps.visibility = View.GONE
            }
            else -> {
                title.setText(R.string.status_on_title)
                refreshStatusLine()
                dot.backgroundTintList = ColorStateList.valueOf(getColor(R.color.accent))
                steps.visibility = View.GONE
                running = true
            }
        }
        line.visibility = if (running) View.VISIBLE else View.GONE
        body.visibility = if (running) View.GONE else View.VISIBLE
        action.visibility = if (running) View.GONE else View.VISIBLE
        findViewById<View>(R.id.turnOff).visibility = if (running) View.VISIBLE else View.GONE
        orb.contentDescription = title.text

        // First open: grow the orb in dark, then light it. Later: animate only a change.
        if (intro) {
            orb.setLit(false, now = true)
            orb.playIntro(delayMs = 100)
            if (running) orb.postDelayed({ orb.setLit(true) }, 900)
        } else orb.setLit(running)

        findViewById<View>(R.id.batteryCard).visibility =
            if (!Ui.isIgnoringBatteryOptimizations(this)) View.VISIBLE else View.GONE
        findViewById<View>(R.id.withdraw).visibility =
            if (BuildConfig.REQUIRE_CONSENT && prefs.consented) View.VISIBLE else View.GONE
    }

    /** Step [current] gets the white badge; earlier steps the lit one; later steps stay grey. */
    private fun showSteps(current: Int) {
        findViewById<View>(R.id.steps).visibility = View.VISIBLE
        listOf(R.id.step1Num, R.id.step2Num).forEachIndexed { i, id ->
            val n = i + 1
            findViewById<TextView>(id).apply {
                when {
                    n < current -> { setBackgroundResource(R.drawable.bg_badge_on); setTextColor(getColor(R.color.on_accent)) }
                    n == current -> { setBackgroundResource(R.drawable.bg_badge_step); setTextColor(getColor(R.color.on_pill)) }
                    else -> { setBackgroundResource(R.drawable.bg_badge); setTextColor(getColor(R.color.ink)) }
                }
            }
        }
    }

    companion object {
        /** Public URL of docs/play/privacy-policy (set once it is hosted). Empty hides the link. */
        const val PRIVACY_POLICY_URL = ""
    }
}
