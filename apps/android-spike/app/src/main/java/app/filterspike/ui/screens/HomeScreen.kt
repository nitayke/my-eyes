package app.filterspike.ui.screens

import androidx.activity.compose.BackHandler
import androidx.annotation.StringRes
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.animateIntAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import app.filterspike.Motion
import app.filterspike.R
import app.filterspike.ui.components.NiCard
import app.filterspike.ui.components.NiDivider
import app.filterspike.ui.components.NiHeroEmblem
import app.filterspike.ui.components.NiIconChip
import app.filterspike.ui.components.NiLevelLadder
import app.filterspike.ui.components.NiNavRow
import app.filterspike.ui.components.NiNumberBadge
import app.filterspike.ui.components.NiPageHeader
import app.filterspike.ui.components.NiPrimaryButton
import app.filterspike.ui.components.NiSecondaryButton
import app.filterspike.ui.components.NiSectionTitle
import app.filterspike.ui.components.NiSegmented
import app.filterspike.ui.components.NiStatusPill
import app.filterspike.ui.components.NiTag
import app.filterspike.ui.components.NiTextButton
import app.filterspike.ui.components.NiToggleRow
import app.filterspike.ui.components.riseIn
import app.filterspike.ui.components.tactileClick
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiMotion
import app.filterspike.ui.theme.NiType
import app.filterspike.ui.theme.noOrphan
import app.filterspike.ui.theme.balanced
import kotlinx.coroutines.delay

/** Where the filter stands, in the order the home screen checks it. */
enum class FilterStatus { NoConsent, ServiceOff, ServiceKilled, Running, BetaExpired }

/** Everything the home screen shows. Built by HomeActivity from Prefs, Stats and the service. */
/** Setup step 3: the filter runs, but the phone may still stop it to save battery. */
private val HomeUiState.batteryStepPending: Boolean
    get() = status == FilterStatus.Running && batteryRestricted && !batteryStepLater

data class HomeUiState(
    val status: FilterStatus,
    val level: Int,
    val coveredToday: Int,
    val streak: Int,
    val batteryRestricted: Boolean,
    /** The user put off setup step 3 (battery); then only the folded battery card reminds. */
    val batteryStepLater: Boolean = false,
    val showWithdraw: Boolean,
    val showPrivacyPolicy: Boolean,
    val showSpikePanel: Boolean,
    val blockMen: Boolean,
    val blurCovers: Boolean,
    val autoSkip: Boolean,
    /** Some protected-screen answers are remembered: offer "ask again". */
    val hasSecureAnswers: Boolean,
    val veilMode: Int,
    val sensitivity: Int,
    val versionName: String,
    /** The opt-in metrics switch and its page exist in this build (play, spike; not the collector). */
    val showMetrics: Boolean = false,
    val metricsOn: Boolean = false,
    /** Apps the user does not filter (spec 3.2.4.1), and whether that list differs from the default. */
    val excludedApps: Set<String> = emptySet(),
    val excludedEdited: Boolean = false,
)

/** What the home screen can ask for. HomeActivity wires each one to the same calls as before. */
class HomeActions(
    val onMainAction: () -> Unit,
    val onTurnOff: () -> Unit,
    /** Opens the battery guide (setup step 3), which then opens the system page. */
    val onBatterySettings: () -> Unit,
    val onBatteryLater: () -> Unit = {},
    val onLevel: (Int) -> Unit,
    val onBlockMen: (Boolean) -> Unit,
    val onBlurCovers: (Boolean) -> Unit,
    val onAutoSkip: (Boolean) -> Unit,
    val onSecureReset: () -> Unit,
    val onVeilMode: (Int) -> Unit,
    val onSensitivity: (Int) -> Unit,
    val onPrivacyPolicy: () -> Unit,
    val onWithdraw: () -> Unit,
    val onSpikePanel: () -> Unit,
    val onMetrics: (Boolean) -> Unit = {},
    /** The exact body of the last report sent and the date it was sent on, or null. */
    val metricsLastSent: () -> Pair<String, String>? = { null },
    /** Today's report so far, as it would be sent tomorrow. */
    val metricsPreview: () -> String = { "" },
    /** Launchable apps for the "apps without filtering" page, sorted by name (slow: runs off the main thread). */
    val loadApps: suspend () -> List<InstalledApp> = { emptyList() },
    /** An app's icon for that page (cached; slow the first time, runs off the main thread). */
    val loadIcon: suspend (String) -> androidx.compose.ui.graphics.ImageBitmap? = { null },
    val onAppExcluded: (String, Boolean) -> Unit = { _, _ -> },
    val onExcludedReset: () -> Unit = {},
)

/** The home screen's pages: the calm main page, the two pages its rows open, and "what was sent" under Settings. */
private enum class HomePage { Main, Settings, Info, Metrics, ExcludedApps }

private val levelTitles = listOf(R.string.level_1_title, R.string.level_2_title,
    R.string.level_3_title, R.string.level_4_title)
private val levelDescs = listOf(R.string.level_1_desc, R.string.level_2_desc,
    R.string.level_3_desc, R.string.level_4_desc)
private val veilNotes = listOf(R.string.veil_note_off, R.string.veil_note_smart, R.string.veil_note_always)
private val sensitivityNotes = listOf(
    R.string.sensitivity_note_relaxed, R.string.sensitivity_note_balanced, R.string.sensitivity_note_strict,
)

/** Title of a level 1..4 (the levels the home screen offers). */
@StringRes
private fun levelTitle(level: Int) = levelTitles[level.coerceIn(1, 4) - 1]

/**
 * Launcher screen, three pages in one place (system back returns to the main page):
 * - Main: the lens with the filter's status, the setup steps while it is off, today's numbers, the
 *   battery note, the collector's card ([flavorSlot], plain Views; empty in other flavors) and two rows
 *   that open the other pages.
 * - Settings: level, options, the scroll cover, and turning the filter off.
 * - Info: privacy, beta, withdrawing consent, licenses, the spike panel and the version.
 */
@Composable
fun HomeScreen(
    state: HomeUiState,
    actions: HomeActions,
    playIntro: Boolean,
    flavorSlot: @Composable () -> Unit = {},
) {
    var page by rememberSaveable { mutableStateOf(HomePage.Main) }
    BackHandler(enabled = page != HomePage.Main) {
        page = if (page == HomePage.Metrics || page == HomePage.ExcludedApps) HomePage.Settings else HomePage.Main
    }

    // First open: the lens starts paused and lights up a moment later; afterwards it follows the status.
    // playIntro turns true once, in onResume after the welcome closes (before the next frame).
    var introDone by rememberSaveable { mutableStateOf(true) }
    LaunchedEffect(playIntro) {
        if (playIntro) { introDone = false; delay(900); introDone = true }
    }
    // The main page's blocks rise in once per open of the screen (not after rotation or coming back
    // from an inner page, and not with the phone's animations off).
    var entrancePlayed by rememberSaveable { mutableStateOf(!Motion.enabled) }
    val playEntrance = !entrancePlayed
    LaunchedEffect(Unit) { entrancePlayed = true }
    val mainScroll = rememberScrollState()

    val rtl = LocalLayoutDirection.current == LayoutDirection.Rtl
    AnimatedContent(
        targetState = page,
        transitionSpec = {
            // Inner pages come in from the end side (the left in Hebrew) and leave the same way.
            val forward = targetState != HomePage.Main
            val sign = (if (forward) 1 else -1) * (if (rtl) -1 else 1)
            (slideInHorizontally(NiMotion.page()) { w -> sign * w / 4 } + fadeIn(NiMotion.page()))
                .togetherWith(slideOutHorizontally(NiMotion.page()) { w -> -sign * w / 8 } + fadeOut(NiMotion.page()))
        },
        label = "homePage",
    ) { p ->
        when (p) {
            HomePage.Main -> MainPage(
                state, actions, lensOn = state.status == FilterStatus.Running && introDone,
                playEntrance = playEntrance, scroll = mainScroll, flavorSlot = flavorSlot,
                onOpen = { page = it },
            )
            HomePage.Settings -> SettingsPage(
                state, actions,
                onOpenMetrics = { page = HomePage.Metrics },
                onOpenExcluded = { page = HomePage.ExcludedApps },
            ) {
                page = HomePage.Main
            }
            HomePage.ExcludedApps -> ExcludedAppsPage(state, actions) { page = HomePage.Settings }
            HomePage.Metrics -> MetricsPage(state, actions) { page = HomePage.Settings }
            HomePage.Info -> InfoPage(state, actions) { page = HomePage.Main }
        }
    }
}

/** Column every page scrolls in: stops at the status bar, ends above the nav bar. */
@Composable
private fun PageColumn(
    scroll: ScrollState,
    content: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit,
) {
    Column(
        Modifier
            .fillMaxSize()
            .statusBarsPadding()
            .verticalScroll(scroll)
            .navigationBarsPadding()
            .padding(horizontal = NiDimens.ScreenPadding)
            .padding(top = 12.dp, bottom = 40.dp),
        content = content,
    )
}

// ---------------------------------------------------------------------------------------------
// Main page

@Composable
private fun MainPage(
    state: HomeUiState,
    actions: HomeActions,
    lensOn: Boolean,
    playEntrance: Boolean,
    scroll: ScrollState,
    flavorSlot: @Composable () -> Unit,
    onOpen: (HomePage) -> Unit,
) {
    val running = state.status == FilterStatus.Running
    PageColumn(scroll) {
        TopRow(state.status, Modifier.riseIn(0, playEntrance))
        Spacer(Modifier.height(8.dp))
        NiHeroEmblem(
            isProtected = lensOn,
            modifier = Modifier.align(Alignment.CenterHorizontally).riseIn(0, playEntrance),
            contentDescription = stringResource(statusTitle(state.status)),
        )
        StatusBlock(state, actions, onOpenSettings = { onOpen(HomePage.Settings) },
            modifier = Modifier.riseIn(1, playEntrance))

        if (running || state.coveredToday > 0 || state.streak > 0) {
            Spacer(Modifier.height(36.dp))
            StatsRow(state.coveredToday, state.streak, Modifier.riseIn(2, playEntrance))
        }

        Spacer(Modifier.height(36.dp))
        Column(verticalArrangement = Arrangement.spacedBy(NiDimens.SectionGap)) {
            // The battery note matters once the service runs (and when the system stopped it).
            val batteryMatters = running || state.status == FilterStatus.ServiceKilled
            AnimatedVisibility(
                visible = state.batteryRestricted && batteryMatters && !state.batteryStepPending,
                enter = fadeIn(NiMotion.default()) + expandVertically(NiMotion.default()),
                exit = fadeOut(NiMotion.default()) + shrinkVertically(NiMotion.default()),
            ) {
                BatteryCard(
                    startOpen = state.status == FilterStatus.ServiceKilled,
                    onOpen = actions.onBatterySettings,
                )
            }
            flavorSlot()
            NavCard(state.level, onOpen, Modifier.riseIn(3, playEntrance))
        }
    }
}

@StringRes
private fun statusTitle(s: FilterStatus) = when (s) {
    FilterStatus.NoConsent -> R.string.status_no_consent_title
    FilterStatus.ServiceOff -> R.string.status_service_off_title
    FilterStatus.ServiceKilled -> R.string.status_service_killed_title
    FilterStatus.Running -> R.string.status_on_title
    FilterStatus.BetaExpired -> R.string.status_beta_expired_title
}

/** The name at the start (a "(…)" suffix, like "beta", becomes a small tag), the status pill at the end. */
@Composable
private fun TopRow(status: FilterStatus, modifier: Modifier = Modifier) {
    val appName = stringResource(R.string.app_name)
    val suffix = remember(appName) { Regex("""^(.*?)\s*\((.+)\)\s*$""").find(appName) }
    Row(modifier.fillMaxWidth().height(44.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(suffix?.groupValues?.get(1) ?: appName, style = NiType.Overline)
        if (suffix != null) {
            Spacer(Modifier.width(8.dp))
            NiTag(suffix.groupValues[2])
        }
        Spacer(Modifier.weight(1f))
        NiStatusPill(
            label = stringResource(
                when (status) {
                    FilterStatus.Running -> R.string.status_pill_on
                    FilterStatus.NoConsent -> R.string.status_pill_off
                    FilterStatus.BetaExpired -> R.string.status_pill_expired
                    else -> R.string.status_pill_action
                }
            ),
            isActive = status == FilterStatus.Running,
            warning = status == FilterStatus.ServiceOff || status == FilterStatus.ServiceKilled || status == FilterStatus.BetaExpired,
        )
    }
}

@Composable
private fun StatusBlock(
    state: HomeUiState,
    actions: HomeActions,
    onOpenSettings: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val serviceLabel = stringResource(R.string.service_label)
    AnimatedContent(
        targetState = state.status,
        transitionSpec = {
            (fadeIn(NiMotion.default()) + scaleIn(NiMotion.default(), initialScale = 0.97f))
                .togetherWith(fadeOut(NiMotion.default()))
        },
        modifier = modifier,
        label = "status",
    ) { status ->
        Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(
                stringResource(statusTitle(status)),
                style = if (status == FilterStatus.Running) NiType.DisplayMetallic else NiType.Display,
                textAlign = TextAlign.Center,
                modifier = Modifier.semantics { heading() },
            )
            Spacer(Modifier.height(12.dp))
            when (status) {
                FilterStatus.Running -> if (state.batteryStepPending) {
                    Text(
                        stringResource(R.string.setup_battery_intro).noOrphan(),
                        style = NiType.Body.balanced(),
                        textAlign = TextAlign.Center,
                    )
                    Spacer(Modifier.height(28.dp))
                    SetupSteps(current = 3)
                    Spacer(Modifier.height(24.dp))
                    NiPrimaryButton(
                        text = stringResource(R.string.action_battery_step),
                        onClick = actions.onBatterySettings,
                        strongHaptic = true,
                    )
                    Spacer(Modifier.height(4.dp))
                    NiTextButton(stringResource(R.string.action_later), onClick = actions.onBatteryLater)
                } else {
                    LevelChip(
                        stringResource(R.string.status_level, state.level, stringResource(levelTitle(state.level))),
                        onClick = onOpenSettings,
                    )
                    Spacer(Modifier.height(12.dp))
                    Text(
                        stringResource(R.string.off_anytime),
                        style = NiType.Caption.balanced(),
                        textAlign = TextAlign.Center,
                    )
                }
                FilterStatus.ServiceKilled -> Text(
                    stringResource(R.string.status_service_killed, serviceLabel).noOrphan(),
                    style = NiType.Body.balanced(),
                    textAlign = TextAlign.Center,
                )
                FilterStatus.BetaExpired -> Text(
                    stringResource(R.string.status_beta_expired_body).noOrphan(),
                    style = NiType.Body.balanced(),
                    textAlign = TextAlign.Center,
                )
                else -> Text(stringResource(R.string.setup_intro).noOrphan(), style = NiType.Body.balanced(), textAlign = TextAlign.Center)
            }

            if (status == FilterStatus.NoConsent || status == FilterStatus.ServiceOff) {
                Spacer(Modifier.height(28.dp))
                SetupSteps(current = if (status == FilterStatus.NoConsent) 1 else 2)
            }

            if (status != FilterStatus.Running && status != FilterStatus.BetaExpired) {
                Spacer(Modifier.height(24.dp))
                NiPrimaryButton(
                    text = stringResource(
                        when (status) {
                            FilterStatus.NoConsent -> R.string.action_enable
                            FilterStatus.ServiceOff -> R.string.action_open_settings
                            else -> R.string.action_restart_service
                        }
                    ),
                    onClick = actions.onMainAction,
                    strongHaptic = true,
                )
            }
        }
    }
}

/** "Level 2 · Revealing clothing ›": the current level, opening the settings page. */
@Composable
private fun LevelChip(text: String, onClick: () -> Unit) {
    Row(
        Modifier
            .height(38.dp)
            .tactileClick(onClick = onClick)
            .clip(CircleShape)
            .background(NiColors.BgSurface)
            .border(1.dp, NiColors.BorderSubtle, CircleShape)
            .padding(start = 18.dp, end = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(text, style = NiType.Supporting.copy(color = NiColors.TextPrimary))
        Spacer(Modifier.width(6.dp))
        Icon(
            painter = painterResource(R.drawable.ic_chevron_forward),
            contentDescription = null,
            tint = NiColors.TextTertiary,
            modifier = Modifier.size(16.dp),
        )
    }
}

/** The three setup steps. Done steps get the techelet check, the current one a raised disc, later ones an outline. */
@Composable
private fun SetupSteps(current: Int) {
    NiCard(Modifier.fillMaxWidth()) {
        StepRow(1, current, stringResource(R.string.step_consent_title), stringResource(R.string.step_consent_sub))
        Spacer(Modifier.height(20.dp))
        StepRow(2, current, stringResource(R.string.step_enable_title), stringResource(R.string.step_enable_sub))
        Spacer(Modifier.height(20.dp))
        StepRow(3, current, stringResource(R.string.step_battery_title), stringResource(R.string.step_battery_sub))
    }
}

@Composable
private fun StepRow(n: Int, current: Int, title: String, sub: String) {
    Row(verticalAlignment = Alignment.Top) {
        NiNumberBadge(n, lit = n == current, accent = n < current)
        Spacer(Modifier.width(16.dp))
        Column(Modifier.weight(1f)) {
            Text(
                title,
                style = NiType.BodyStrong.copy(
                    color = if (n == current) NiColors.TextPrimary else NiColors.TextSecondary,
                ),
            )
            Text(sub.noOrphan(), style = if (n == current) NiType.Supporting else NiType.Caption)
        }
    }
}

/**
 * Battery restriction, folded to one line with an amber dot; a tap unfolds the explanation and the
 * button. Opens unfolded when the system already stopped the service (the status text points here).
 */
@Composable
private fun BatteryCard(startOpen: Boolean, onOpen: () -> Unit) {
    var open by rememberSaveable { mutableStateOf(startOpen) }
    LaunchedEffect(startOpen) { if (startOpen) open = true }
    val turn by animateFloatAsState(if (open) 180f else 0f, NiMotion.default(), label = "batteryChevron")
    NiCard(Modifier.fillMaxWidth(), contentPadding = PaddingValues(horizontal = 20.dp, vertical = 4.dp)) {
        Row(
            Modifier
                .fillMaxWidth()
                .tactileClick { open = !open }
                .padding(vertical = 16.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(Modifier.size(8.dp).clip(CircleShape).background(NiColors.StatusWarning))
            Spacer(Modifier.width(14.dp))
            Text(stringResource(R.string.battery_title), style = NiType.BodyStrong, modifier = Modifier.weight(1f))
            Icon(
                painter = painterResource(R.drawable.ic_chevron_down),
                contentDescription = null,
                tint = NiColors.TextTertiary,
                modifier = Modifier.size(20.dp).rotate(turn),
            )
        }
        AnimatedVisibility(
            visible = open,
            enter = fadeIn(NiMotion.default()) + expandVertically(NiMotion.default()),
            exit = fadeOut(NiMotion.default()) + shrinkVertically(NiMotion.default()),
        ) {
            Column(Modifier.padding(bottom = 16.dp)) {
                Text(stringResource(R.string.battery_body).noOrphan(), style = NiType.Supporting)
                Spacer(Modifier.height(16.dp))
                NiSecondaryButton(stringResource(R.string.battery_action), onClick = onOpen)
            }
        }
    }
}

/** Today's two numbers, light and large on the black, rolling up when they change. */
@Composable
private fun StatsRow(covered: Int, streak: Int, modifier: Modifier = Modifier) {
    Row(modifier.fillMaxWidth().height(IntrinsicSize.Min), verticalAlignment = Alignment.CenterVertically) {
        Metric(covered, stringResource(R.string.stats_covered_today), Modifier.weight(1f))
        Box(Modifier.width(1.dp).fillMaxHeight().padding(vertical = 8.dp).background(NiColors.DividerSubtle))
        Metric(streak, stringResource(R.string.stats_streak), Modifier.weight(1f))
    }
}

@Composable
private fun Metric(value: Int, label: String, modifier: Modifier) {
    // Counts up from 0 on first show, then rolls between values.
    var target by rememberSaveable { mutableStateOf(0) }
    LaunchedEffect(value) { target = value }
    val shown by animateIntAsState(target, tween(1100), label = "metric")
    Column(modifier, horizontalAlignment = Alignment.CenterHorizontally) {
        Text(shown.toString(), style = NiType.HeroMetricMetallic)
        Spacer(Modifier.height(2.dp))
        Text(label, style = NiType.Caption)
    }
}

/** The two rows that open the inner pages. */
@Composable
private fun NavCard(level: Int, onOpen: (HomePage) -> Unit, modifier: Modifier = Modifier) {
    NiCard(modifier.fillMaxWidth(), contentPadding = PaddingValues(horizontal = 20.dp, vertical = 4.dp)) {
        NiNavRow(
            R.drawable.ic_sliders,
            stringResource(R.string.nav_settings_title),
            stringResource(R.string.status_level, level, stringResource(levelTitle(level))),
            onClick = { onOpen(HomePage.Settings) },
        )
        NiDivider(startIndent = 56.dp)
        NiNavRow(
            R.drawable.ic_lock,
            stringResource(R.string.nav_info_title),
            stringResource(R.string.home_privacy_headline),
            onClick = { onOpen(HomePage.Info) },
        )
    }
}

// ---------------------------------------------------------------------------------------------
// Settings page

@Composable
private fun SettingsPage(
    state: HomeUiState,
    actions: HomeActions,
    onOpenMetrics: () -> Unit,
    onOpenExcluded: () -> Unit,
    onBack: () -> Unit,
) {
    PageColumn(rememberScrollState()) {
        NiPageHeader(stringResource(R.string.nav_settings_title), onBack)
        Spacer(Modifier.height(28.dp))
        Column(verticalArrangement = Arrangement.spacedBy(NiDimens.SectionGap + 8.dp)) {
            Group(stringResource(R.string.home_level_title), trailing = stringResource(R.string.home_level_hint)) {
                NiCard(Modifier.fillMaxWidth(), contentPadding = PaddingValues(horizontal = 20.dp, vertical = 4.dp)) {
                    NiLevelLadder(
                        titles = levelTitles.map { stringResource(it) },
                        descriptions = levelDescs.map { stringResource(it) },
                        selected = state.level,
                        onSelect = actions.onLevel,
                        recommended = 2,
                        recommendedLabel = stringResource(R.string.level_recommended),
                    )
                }
            }
            Group(stringResource(R.string.home_sensitivity_title)) {
                NiSegmented(
                    options = listOf(
                        stringResource(R.string.home_sensitivity_relaxed),
                        stringResource(R.string.home_sensitivity_balanced),
                        stringResource(R.string.home_sensitivity_strict),
                    ),
                    selected = state.sensitivity,
                    onSelect = actions.onSensitivity,
                )
                AnimatedContent(
                    targetState = state.sensitivity,
                    transitionSpec = { fadeIn(NiMotion.default()).togetherWith(fadeOut(NiMotion.default())) },
                    label = "sensitivityNote",
                ) { m ->
                    Text(
                        stringResource(sensitivityNotes[m]).noOrphan(),
                        style = NiType.Caption,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 4.dp),
                    )
                }
            }
            Group(stringResource(R.string.home_options_title)) {
                NiCard(Modifier.fillMaxWidth(), contentPadding = PaddingValues(horizontal = 20.dp, vertical = 4.dp)) {
                    NiToggleRow(R.drawable.ic_person, stringResource(R.string.home_block_men),
                        stringResource(R.string.home_block_men_sub), state.blockMen, actions.onBlockMen)
                    NiDivider(startIndent = 56.dp)
                    NiToggleRow(R.drawable.ic_drop, stringResource(R.string.home_blur_covers),
                        stringResource(R.string.home_blur_covers_sub), state.blurCovers, actions.onBlurCovers)
                    NiDivider(startIndent = 56.dp)
                    NiToggleRow(R.drawable.ic_skip, stringResource(R.string.home_auto_skip),
                        stringResource(R.string.home_auto_skip_sub), state.autoSkip, actions.onAutoSkip)
                    NiDivider(startIndent = 56.dp)
                    NiNavRow(R.drawable.ic_eye_off, stringResource(R.string.excluded_title),
                        stringResource(R.string.excluded_row_sub), onOpenExcluded)
                }
                if (state.hasSecureAnswers) {
                    NiTextButton(
                        stringResource(R.string.home_secure_reset),
                        actions.onSecureReset,
                        modifier = Modifier.align(Alignment.CenterHorizontally),
                    )
                }
            }
            Group(stringResource(R.string.home_veil_title)) {
                NiSegmented(
                    options = listOf(
                        stringResource(R.string.home_veil_off),
                        stringResource(R.string.home_veil_smart),
                        stringResource(R.string.home_veil_always),
                    ),
                    selected = state.veilMode,
                    onSelect = actions.onVeilMode,
                )
                AnimatedContent(
                    targetState = state.veilMode,
                    transitionSpec = { fadeIn(NiMotion.default()).togetherWith(fadeOut(NiMotion.default())) },
                    label = "veilNote",
                ) { m ->
                    Text(
                        stringResource(veilNotes[m]).noOrphan(),
                        style = NiType.Caption,
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 4.dp),
                    )
                }
            }
            if (state.showMetrics) {
                Group(stringResource(R.string.home_metrics_title)) {
                    NiCard(Modifier.fillMaxWidth(), contentPadding = PaddingValues(horizontal = 20.dp, vertical = 4.dp)) {
                        NiToggleRow(R.drawable.ic_sliders, stringResource(R.string.home_metrics_toggle),
                            stringResource(R.string.home_metrics_toggle_sub), state.metricsOn, actions.onMetrics)
                        NiDivider(startIndent = 56.dp)
                        NiNavRow(R.drawable.ic_eye, stringResource(R.string.home_metrics_sent),
                            stringResource(R.string.home_metrics_sent_sub), onOpenMetrics)
                    }
                }
            }
            if (state.status == FilterStatus.Running) {
                // Always one tap away, never hidden (spec 1.2.3), just not the loudest thing on the screen.
                NiTextButton(
                    stringResource(R.string.action_turn_off),
                    actions.onTurnOff,
                    modifier = Modifier.align(Alignment.CenterHorizontally),
                )
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// "What was sent" page (spec 6.2.8): the exact body of the last report, and today's report so far

@Composable
private fun MetricsPage(state: HomeUiState, actions: HomeActions, onBack: () -> Unit) {
    val last = remember { actions.metricsLastSent() }
    val preview = remember { actions.metricsPreview() }
    PageColumn(rememberScrollState()) {
        NiPageHeader(stringResource(R.string.metrics_page_title), onBack)
        Spacer(Modifier.height(28.dp))
        Column(verticalArrangement = Arrangement.spacedBy(NiDimens.SectionGap)) {
            Text(stringResource(R.string.metrics_intro).noOrphan(), style = NiType.Supporting)
            if (!state.metricsOn) Text(stringResource(R.string.metrics_off_note), style = NiType.Caption)
            Group(stringResource(R.string.metrics_last_title)) {
                if (last == null) {
                    Text(stringResource(R.string.metrics_none_sent), style = NiType.Supporting)
                } else {
                    Text(stringResource(R.string.metrics_last_on, "\u2068${last.second}\u2069"), style = NiType.Caption)
                    ReportBox(last.first)
                }
            }
            Group(stringResource(R.string.metrics_preview_title)) {
                Text(stringResource(R.string.metrics_preview_note).noOrphan(), style = NiType.Caption)
                ReportBox(preview)
            }
        }
    }
}

/** The report text exactly as sent: left to right, monospace, never rewrapped into the RTL page. */
@Composable
private fun ReportBox(body: String) {
    androidx.compose.runtime.CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Ltr) {
        Text(
            body,
            style = NiType.Caption.copy(
                fontFamily = androidx.compose.ui.text.font.FontFamily.Monospace,
                color = NiColors.TextPrimary,
                textDirection = androidx.compose.ui.text.style.TextDirection.Ltr,
            ),
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(NiDimens.CardRadius))
                .background(NiColors.BgSurface)
                .border(1.dp, NiColors.BorderSubtle, RoundedCornerShape(NiDimens.CardRadius))
                .padding(16.dp),
        )
    }
}

/** A captioned group: the quiet overline, then its content. */
@Composable
private fun Group(
    caption: String,
    trailing: String? = null,
    content: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit,
) {
    Column(verticalArrangement = Arrangement.spacedBy(NiDimens.CaptionGap)) {
        NiSectionTitle(caption, trailing = trailing)
        content()
    }
}

// ---------------------------------------------------------------------------------------------
// Info page

@Composable
private fun InfoPage(state: HomeUiState, actions: HomeActions, onBack: () -> Unit) {
    PageColumn(rememberScrollState()) {
        NiPageHeader(stringResource(R.string.nav_info_title), onBack)
        Spacer(Modifier.height(28.dp))
        Column(verticalArrangement = Arrangement.spacedBy(NiDimens.SectionGap)) {
            PrivacyCard(state.showPrivacyPolicy, actions.onPrivacyPolicy)
            NiCard(Modifier.fillMaxWidth()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    NiIconChip(R.drawable.ic_info)
                    Spacer(Modifier.width(16.dp))
                    Text(stringResource(R.string.home_beta_title), style = NiType.Subheading,
                        modifier = Modifier.weight(1f).semantics { heading() })
                }
                Spacer(Modifier.height(14.dp))
                Text(stringResource(R.string.home_beta_note).noOrphan(), style = NiType.Supporting)
            }
            Spacer(Modifier.height(8.dp))
            Footer(state, actions)
        }
    }
}

/** The privacy promise: the one card here with the techelet border. */
@Composable
private fun PrivacyCard(showPolicy: Boolean, onPolicy: () -> Unit) {
    NiCard(Modifier.fillMaxWidth(), isActive = true) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            NiIconChip(R.drawable.ic_lock, accent = true)
            Spacer(Modifier.width(16.dp))
            Text(stringResource(R.string.home_privacy_headline), style = NiType.Subheading,
                modifier = Modifier.weight(1f).semantics { heading() })
        }
        Spacer(Modifier.height(14.dp))
        Text(stringResource(R.string.home_privacy_note).noOrphan(), style = NiType.Supporting)
        if (showPolicy) {
            Spacer(Modifier.height(8.dp))
            NiTextButton(stringResource(R.string.home_privacy_policy), onPolicy, color = NiColors.TextPrimary)
        }
    }
}

@Composable
private fun Footer(state: HomeUiState, actions: HomeActions) {
    var showLicenses by rememberSaveable { mutableStateOf(false) }
    if (showLicenses)
        NiNoteDialog(R.string.home_licenses_title, R.string.home_licenses_note) { showLicenses = false }
    Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
        if (state.showWithdraw)
            NiTextButton(stringResource(R.string.home_withdraw), actions.onWithdraw, color = NiColors.StatusDanger)
        NiTextButton(stringResource(R.string.home_licenses_title), { showLicenses = true })
        if (state.showSpikePanel)
            NiTextButton(stringResource(R.string.home_spike_panel), actions.onSpikePanel)
        Spacer(Modifier.height(12.dp))
        // Isolate the Latin version string (FSI ... PDI) so it doesn't reorder inside the RTL sentence,
        // whatever the phone's own locale is.
        Text(
            stringResource(R.string.home_version, "⁨${state.versionName}⁩"),
            style = NiType.Label.copy(color = NiColors.TextTertiary),
        )
    }
}

/** Plain dialog for the licenses note, in the same dark surfaces (no Material AlertDialog look). */
@Composable
private fun NiNoteDialog(@StringRes title: Int, @StringRes body: Int, onDismiss: () -> Unit) {
    androidx.compose.ui.window.Dialog(onDismissRequest = onDismiss) {
        Column(
            Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(NiDimens.CardRadius))
                .background(NiColors.BgSurfaceElevated)
                .border(1.dp, NiColors.BorderHighlight, RoundedCornerShape(NiDimens.CardRadius))
                .padding(24.dp),
        ) {
            Text(stringResource(title), style = NiType.Subheading)
            Spacer(Modifier.height(12.dp))
            Text(stringResource(body).noOrphan(), style = NiType.Supporting)
            Spacer(Modifier.height(24.dp))
            NiPrimaryButton(stringResource(R.string.ok), onClick = onDismiss)
        }
    }
}
