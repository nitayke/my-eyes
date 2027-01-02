package app.filterspike.ui.screens

import android.icu.text.MessageFormat
import android.icu.text.NumberFormat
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
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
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
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import app.filterspike.BackgroundStep
import app.filterspike.FilterStatus
import app.filterspike.HomeStatus
import app.filterspike.Motion
import app.filterspike.R
import app.filterspike.SinceCheck
import app.filterspike.ui.components.NiBottomBar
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
import java.util.Locale
import kotlinx.coroutines.delay

/** Everything the home screen shows. Built by HomeActivity from Prefs, Stats and the service. */
data class HomeUiState(
    val status: FilterStatus,
    /** The filter worked on this phone before: when it is off now, it was turned off, and the setup steps stay away. */
    val ranBefore: Boolean,
    val level: Int,
    /** The user never said whether the level the app came with fits: ask, once. */
    val askLevel: Boolean = false,
    /** Android has not allowed notifications yet and the user was not asked: ask, once, whether to say it when the filter stops. */
    val askNotice: Boolean = false,
    /** Home has not yet offered the optional family Private DNS setup (spec 4.2.6): offer once after setup. */
    val askDns: Boolean = false,
    val checkedToday: Int,
    val coveredToday: Int,
    /** null = never. */
    val lastCheck: SinceCheck? = null,
    val streak: Int,
    /** What still lets the phone stop the filter (setup step 3). */
    val background: BackgroundStep,
    /** The user put that step off; then only the folded card reminds. */
    val batteryStepLater: Boolean = false,
    val showWithdraw: Boolean,
    val showPrivacyPolicy: Boolean,
    val showSpikePanel: Boolean,
    val blurCovers: Boolean,
    val revealButton: Boolean,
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
    /** There is an address to write to. */
    val showContact: Boolean = false,
)

/** Setup step 3 comes now: the filter runs, but the phone may still stop it in the background. */
private val HomeUiState.backgroundStepPending: Boolean
    get() = status == FilterStatus.Running && background != BackgroundStep.None && !batteryStepLater

/** The service's switch is on, whether or not the filter works. */
private val HomeUiState.switchedOn: Boolean
    get() = status != FilterStatus.NoConsent && status != FilterStatus.ServiceOff

/** What the home screen can ask for. HomeActivity wires each one to the same calls as before. */
class HomeActions(
    val onMainAction: () -> Unit,
    val onTurnOff: () -> Unit,
    /** Opens the guide for [HomeUiState.background] (setup step 3), which then opens the system page. */
    val onBatterySettings: () -> Unit,
    val onBatteryLater: () -> Unit = {},
    val onLevel: (Int) -> Unit,
    /** Either answer to the one-time question about the level. */
    val onLevelAnswered: () -> Unit = {},
    val onBlurCovers: (Boolean) -> Unit,
    val onRevealButton: (Boolean) -> Unit,
    val onAutoSkip: (Boolean) -> Unit,
    val onSecureReset: () -> Unit,
    /** The answer to the one-time question about the notification. */
    val onNotice: (Boolean) -> Unit = {},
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
    /** Copies the Private DNS family hostname and opens system DNS settings (spec 4.2.6). */
    val onPrivateDnsOpen: () -> Unit = {},
    /** Copies the Private DNS family hostname only. */
    val onPrivateDnsCopy: () -> Unit = {},
    /** Either answer to the one-time Private DNS offer after setup. */
    val onDnsAnswered: () -> Unit = {},
    /** Opens a mail to us in the phone's mail app. */
    val onContact: () -> Unit = {},
)

/** The home screen's pages: the calm main page, the two pages its rows open, and inner pages under Settings. */
private enum class HomePage { Main, Settings, Info, Metrics, ExcludedApps, PrivateDns }

private val levelTitles = listOf(R.string.level_1_title, R.string.level_2_title, R.string.level_3_title)
private val levelDescs = listOf(R.string.level_1_desc, R.string.level_2_desc, R.string.level_3_desc)
private val veilNotes = listOf(R.string.veil_note_off, R.string.veil_note_smart, R.string.veil_note_always)
private val sensitivityNotes = listOf(
    R.string.sensitivity_note_relaxed, R.string.sensitivity_note_balanced, R.string.sensitivity_note_strict,
)

/** Title of a level 1..3 (the levels the home screen offers). */
@StringRes
private fun levelTitle(level: Int) = levelTitles[level.coerceIn(1, levelTitles.size) - 1]

/**
 * Launcher screen, three pages in one place (system back returns to the main page):
 * - Main: the lens with the filter's status, the setup steps until it worked once, today's numbers and the last check, the
 *   one-time question about the level, the battery note, the collector's card ([flavorSlot], plain Views; empty in other
 *   flavors) and the rows that open the other pages and a mail to us. The main button is pinned under it.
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
    var dnsFromMain by rememberSaveable { mutableStateOf(false) }
    BackHandler(enabled = page != HomePage.Main) {
        page = when (page) {
            HomePage.Metrics, HomePage.ExcludedApps -> HomePage.Settings
            HomePage.PrivateDns -> if (dnsFromMain) HomePage.Main else HomePage.Settings
            else -> HomePage.Main
        }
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
    // Coming back finds a page as it was left (where it was scrolled to, the numbers); the settings opened from home start at the top.
    val pages = rememberSaveableStateHolder()
    LaunchedEffect(page) { if (page == HomePage.Main) pages.removeState(HomePage.Settings) }
    AnimatedContent(
        targetState = page,
        transitionSpec = {
            // Inner pages come in from the end side (the left in Hebrew) and leave the same way.
            val forward = targetState.ordinal > initialState.ordinal
            val sign = (if (forward) 1 else -1) * (if (rtl) -1 else 1)
            (slideInHorizontally(NiMotion.page()) { w -> sign * w / 4 } + fadeIn(NiMotion.page()))
                .togetherWith(slideOutHorizontally(NiMotion.page()) { w -> -sign * w / 8 } + fadeOut(NiMotion.page()))
        },
        label = "homePage",
    ) { p ->
        pages.SaveableStateProvider(p) {
            when (p) {
                HomePage.Main -> MainPage(
                    state, actions, lensOn = state.status == FilterStatus.Running && introDone,
                    playEntrance = playEntrance, scroll = mainScroll, flavorSlot = flavorSlot,
                    onOpen = {
                        if (it == HomePage.PrivateDns) dnsFromMain = true
                        page = it
                    },
                )
                HomePage.Settings -> SettingsPage(
                    state, actions,
                    onOpenMetrics = { page = HomePage.Metrics },
                    onOpenExcluded = { page = HomePage.ExcludedApps },
                    onOpenPrivateDns = { dnsFromMain = false; page = HomePage.PrivateDns },
                ) {
                    page = HomePage.Main
                }
                HomePage.ExcludedApps -> ExcludedAppsPage(state, actions) { page = HomePage.Settings }
                HomePage.PrivateDns -> PrivateDnsPage(actions) {
                    page = if (dnsFromMain) HomePage.Main else HomePage.Settings
                }
                HomePage.Metrics -> MetricsPage(state, actions) { page = HomePage.Settings }
                HomePage.Info -> InfoPage(state, actions) { page = HomePage.Main }
            }
        }
    }
}

/** Column every page scrolls in: stops at the status bar, ends above the nav bar ([aboveBar]: above the pinned button). */
@Composable
private fun PageColumn(
    scroll: ScrollState,
    modifier: Modifier = Modifier,
    aboveBar: Boolean = false,
    content: @Composable ColumnScope.() -> Unit,
) {
    Column(
        modifier
            .fillMaxSize()
            .statusBarsPadding()
            .verticalScroll(scroll)
            .then(if (aboveBar) Modifier else Modifier.navigationBarsPadding())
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
    val button = mainButton(state)
    Column(Modifier.fillMaxSize()) {
        PageColumn(scroll, Modifier.weight(1f), aboveBar = button != null) {
            TopRow(state, Modifier.riseIn(0, playEntrance))
            Spacer(Modifier.height(8.dp))
            NiHeroEmblem(
                isProtected = lensOn,
                height = if (LocalConfiguration.current.screenHeightDp < 720) 168.dp else 240.dp,   // small phones: the card under it comes up
                modifier = Modifier.align(Alignment.CenterHorizontally).riseIn(0, playEntrance),
                contentDescription = stringResource(statusTitle(state)),
            )
            StatusBlock(state, onOpenSettings = { onOpen(HomePage.Settings) }, modifier = Modifier.riseIn(1, playEntrance))

            if (state.checkedToday > 0 || state.lastCheck != null) {
                Spacer(Modifier.height(36.dp))
                Column(Modifier.fillMaxWidth().riseIn(2, playEntrance), verticalArrangement = Arrangement.spacedBy(16.dp)) {
                    if (state.checkedToday > 0) StatsRow(state.checkedToday, state.coveredToday)
                    if (state.lastCheck != null) LastCheck(state.lastCheck, state.streak)
                }
            }

            Spacer(Modifier.height(36.dp))
            Column(verticalArrangement = Arrangement.spacedBy(NiDimens.SectionGap)) {
                AnimatedVisibility(
                    visible = state.askLevel && state.status == FilterStatus.Running && !state.backgroundStepPending,
                    enter = fadeIn(NiMotion.default()) + expandVertically(NiMotion.default()),
                    exit = fadeOut(NiMotion.default()) + shrinkVertically(NiMotion.default()),
                ) {
                    QuestionCard(
                        stringResource(R.string.home_level_question, state.level, stringResource(levelTitle(state.level))), null,
                        R.string.home_level_keep to actions.onLevelAnswered,
                        R.string.home_level_choose to { actions.onLevelAnswered(); onOpen(HomePage.Settings) },
                    )
                }
                AnimatedVisibility(   // one question at a time
                    visible = state.askNotice && !state.askLevel && state.status == FilterStatus.Running && !state.backgroundStepPending,
                    enter = fadeIn(NiMotion.default()) + expandVertically(NiMotion.default()),
                    exit = fadeOut(NiMotion.default()) + shrinkVertically(NiMotion.default()),
                ) {
                    QuestionCard(
                        stringResource(R.string.home_notice_question), stringResource(R.string.home_notice_sub),
                        R.string.home_notice_yes to { actions.onNotice(true) }, R.string.home_notice_no to { actions.onNotice(false) },
                    )
                }
                AnimatedVisibility(   // one question at a time, after level and notification
                    visible = state.askDns && !state.askLevel && !state.askNotice && state.status == FilterStatus.Running && !state.backgroundStepPending,
                    enter = fadeIn(NiMotion.default()) + expandVertically(NiMotion.default()),
                    exit = fadeOut(NiMotion.default()) + shrinkVertically(NiMotion.default()),
                ) {
                    QuestionCard(
                        stringResource(R.string.home_dns_question), stringResource(R.string.home_dns_sub),
                        R.string.home_dns_yes to { actions.onDnsAnswered(); onOpen(HomePage.PrivateDns) },
                        R.string.home_dns_no to actions.onDnsAnswered,
                    )
                }
                // The battery note matters once the service is on.
                AnimatedVisibility(
                    visible = state.background != BackgroundStep.None && state.switchedOn && !state.backgroundStepPending,
                    enter = fadeIn(NiMotion.default()) + expandVertically(NiMotion.default()),
                    exit = fadeOut(NiMotion.default()) + shrinkVertically(NiMotion.default()),
                ) {
                    BatteryCard(state.background, onOpen = actions.onBatterySettings)
                }
                flavorSlot()
                NavCard(state, onOpen, actions.onContact, Modifier.riseIn(3, playEntrance))
            }
        }
        if (button != null) NiBottomBar(Modifier.navigationBarsPadding()) {
            NiPrimaryButton(
                text = stringResource(button),
                onClick = if (state.backgroundStepPending) actions.onBatterySettings else actions.onMainAction,
                strongHaptic = true,
            )
            if (state.backgroundStepPending) NiTextButton(
                stringResource(R.string.action_later),
                actions.onBatteryLater,
                modifier = Modifier.align(Alignment.CenterHorizontally),
            )
        }
    }
}

/** The one main button: what to do next. None while the filter works, or is about to. */
private fun mainButton(state: HomeUiState): Int? = when (state.status) {
    FilterStatus.NoConsent -> R.string.action_enable
    FilterStatus.ServiceOff -> if (state.ranBefore) R.string.action_turn_on_again else R.string.action_open_settings
    FilterStatus.Starting -> null
    FilterStatus.ServiceKilled, FilterStatus.ModelFailed -> R.string.action_restart
    FilterStatus.Running -> when {
        !state.backgroundStepPending -> null
        state.background == BackgroundStep.Autostart -> R.string.action_autostart_step
        else -> R.string.action_battery_step
    }
}

@StringRes
private fun statusTitle(state: HomeUiState) = when (state.status) {
    FilterStatus.NoConsent -> R.string.status_off_title
    FilterStatus.ServiceOff -> if (state.ranBefore) R.string.status_off_title else R.string.status_service_off_title
    FilterStatus.Starting -> R.string.status_starting_title
    FilterStatus.ServiceKilled -> R.string.status_service_killed_title
    FilterStatus.ModelFailed -> R.string.status_failed_title
    FilterStatus.Running -> R.string.status_on_title
}

/** The sentence under the title; none when there is nothing to explain. */
private fun statusBody(state: HomeUiState): Int? = when (state.status) {
    FilterStatus.NoConsent -> if (state.ranBefore) R.string.status_withdrawn else R.string.setup_intro
    FilterStatus.ServiceOff -> if (state.ranBefore) R.string.status_off else R.string.setup_intro
    FilterStatus.Starting -> R.string.status_starting
    FilterStatus.ServiceKilled -> R.string.status_service_killed
    FilterStatus.ModelFailed -> R.string.status_failed
    FilterStatus.Running -> when {
        !state.backgroundStepPending -> null
        state.background == BackgroundStep.Autostart -> R.string.setup_autostart_intro
        else -> R.string.setup_battery_intro
    }
}

/** Which of the three setup steps is next; null when the setup is over. */
private fun setupStep(state: HomeUiState): Int? = when (state.status) {
    FilterStatus.NoConsent -> if (state.ranBefore) null else 1
    FilterStatus.ServiceOff -> if (state.ranBefore) null else 2
    else -> if (state.backgroundStepPending) 3 else null
}

/** The name at the start, the status pill at the end. */
@Composable
private fun TopRow(state: HomeUiState, modifier: Modifier = Modifier) {
    Row(modifier.fillMaxWidth().heightIn(min = 44.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(stringResource(R.string.app_name), style = NiType.Overline)
        Spacer(Modifier.weight(1f))
        NiStatusPill(
            label = stringResource(
                when (state.status) {
                    FilterStatus.Running -> R.string.status_pill_on
                    FilterStatus.Starting -> R.string.status_pill_starting
                    FilterStatus.NoConsent -> R.string.status_pill_off
                    FilterStatus.ServiceOff -> if (state.ranBefore) R.string.status_pill_off else R.string.status_pill_action
                    FilterStatus.ServiceKilled, FilterStatus.ModelFailed -> R.string.status_pill_action
                }
            ),
            isActive = state.status == FilterStatus.Running,
            warning = state.status == FilterStatus.ServiceOff || state.status == FilterStatus.ServiceKilled ||
                state.status == FilterStatus.ModelFailed,
        )
    }
}

@Composable
private fun StatusBlock(state: HomeUiState, onOpenSettings: () -> Unit, modifier: Modifier = Modifier) {
    AnimatedContent(
        targetState = state.status,
        transitionSpec = {
            (fadeIn(NiMotion.default()) + scaleIn(NiMotion.default(), initialScale = 0.97f))
                .togetherWith(fadeOut(NiMotion.default()))
        },
        modifier = modifier,
        label = "status",
    ) { status ->
        val shown = state.copy(status = status)   // the one fading out keeps its own words
        Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(
                stringResource(statusTitle(shown)),
                style = if (status == FilterStatus.Running) NiType.DisplayMetallic else NiType.Display,
                textAlign = TextAlign.Center,
                modifier = Modifier.semantics { heading() },
            )
            Spacer(Modifier.height(12.dp))
            val body = statusBody(shown)
            if (body != null) {
                Text(
                    stringResource(body).noOrphan(),
                    style = NiType.Body.balanced(),
                    textAlign = TextAlign.Center,
                )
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
            val step = setupStep(shown)
            if (step != null) {
                Spacer(Modifier.height(28.dp))
                SetupSteps(step, autostart = step == 3 && state.background == BackgroundStep.Autostart)
            }
        }
    }
}

/** "Level 2 · Revealing clothing ›": the current level, opening the settings page. */
@Composable
private fun LevelChip(text: String, onClick: () -> Unit) {
    Row(
        Modifier
            .heightIn(min = 38.dp)
            .tactileClick(onClick = onClick)
            .clip(CircleShape)
            .background(NiColors.BgSurface)
            .border(1.dp, NiColors.BorderSubtle, CircleShape)
            .padding(start = 18.dp, end = 12.dp, top = 8.dp, bottom = 8.dp),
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

/**
 * The three setup steps. Done steps get the techelet check, the current one a raised disc, later ones an outline. [autostart]: the
 * battery half of step 3 is done, and Xiaomi's second switch is left.
 */
@Composable
private fun SetupSteps(current: Int, autostart: Boolean) {
    NiCard(Modifier.fillMaxWidth()) {
        StepRow(1, current, stringResource(R.string.step_consent_title), stringResource(R.string.step_consent_sub))
        Spacer(Modifier.height(20.dp))
        StepRow(2, current, stringResource(R.string.step_enable_title), stringResource(R.string.step_enable_sub))
        Spacer(Modifier.height(20.dp))
        StepRow(
            3, current,
            stringResource(if (autostart) R.string.step_autostart_title else R.string.step_battery_title),
            stringResource(if (autostart) R.string.step_autostart_sub else R.string.step_battery_sub),
        )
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

/** A question that is asked once, after the setup, with its two answers: does the level fit, and may we say it when the filter stops? */
@Composable
private fun QuestionCard(question: String, sub: String?, first: Pair<Int, () -> Unit>, second: Pair<Int, () -> Unit>) {
    NiCard(Modifier.fillMaxWidth()) {
        Text(question.noOrphan(), style = NiType.BodyStrong)
        if (sub != null) {
            Spacer(Modifier.height(6.dp))
            Text(sub.noOrphan(), style = NiType.Supporting)
        }
        Spacer(Modifier.height(16.dp))
        if (LocalDensity.current.fontScale >= 1.3f) Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {   // half a card is too narrow for large text
            NiSecondaryButton(stringResource(first.first), first.second)
            NiSecondaryButton(stringResource(second.first), second.second)
        } else Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            NiSecondaryButton(stringResource(first.first), first.second, Modifier.weight(1f))
            NiSecondaryButton(stringResource(second.first), second.second, Modifier.weight(1f))
        }
    }
}

/** What still lets the phone stop the filter, folded to one line with an amber dot; a tap unfolds the explanation and the button. */
@Composable
private fun BatteryCard(step: BackgroundStep, onOpen: () -> Unit) {
    var open by rememberSaveable { mutableStateOf(false) }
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
                Text(
                    stringResource(if (step == BackgroundStep.Autostart) R.string.autostart_body else R.string.battery_body).noOrphan(),
                    style = NiType.Supporting,
                )
                Spacer(Modifier.height(16.dp))
                NiSecondaryButton(stringResource(R.string.battery_action), onClick = onOpen)
            }
        }
    }
}

/** Today's two numbers, light and large on the black, rolling up when they change. */
@Composable
private fun StatsRow(checked: Int, covered: Int) {
    // A size in dp: they are large as they are, and growing with the phone's text size would push them out of their half.
    val size = with(LocalDensity.current) { HomeStatus.numberSize(checked).dp.toSp() }
    val style = NiType.HeroMetricMetallic.copy(fontSize = size, lineHeight = size * 1.08f, letterSpacing = (-0.03).em)
    Row(Modifier.fillMaxWidth().height(IntrinsicSize.Min), verticalAlignment = Alignment.CenterVertically) {
        Metric(checked, stringResource(R.string.stats_checked_today), style, Modifier.weight(1f))
        Box(Modifier.width(1.dp).fillMaxHeight().padding(vertical = 8.dp).background(NiColors.DividerSubtle))
        Metric(covered, stringResource(R.string.stats_covered_today), style, Modifier.weight(1f))
    }
}

@Composable
private fun Metric(value: Int, label: String, style: TextStyle, modifier: Modifier) {
    // Counts up from 0 on first show, then rolls between values.
    var target by rememberSaveable { mutableStateOf(0) }
    LaunchedEffect(value) { target = value }
    val shown by animateIntAsState(target, tween(1100), label = "metric")
    val language = stringResource(R.string.ui_language)
    Column(modifier, horizontalAlignment = Alignment.CenterHorizontally) {
        Text(remember(shown, language) { NumberFormat.getIntegerInstance(Locale.forLanguageTag(language)).format(shown) }, style = style)
        Spacer(Modifier.height(2.dp))
        Text(label, style = NiType.Caption, textAlign = TextAlign.Center)
    }
}

/** One quiet line under the numbers: when the last check was, and from the second day also the days in a row. */
@Composable
private fun LastCheck(since: SinceCheck, streak: Int) {
    val ago = when (since.span) {
        SinceCheck.Span.Moment -> stringResource(R.string.stats_ago_moment)
        SinceCheck.Span.Minutes -> counted(R.string.stats_ago_minutes, since.n)
        SinceCheck.Span.Hours -> counted(R.string.stats_ago_hours, since.n)
        SinceCheck.Span.Days -> counted(R.string.stats_ago_days, since.n)
    }
    val last = stringResource(R.string.stats_last_check, ago)
    Text(
        if (streak < 2) last else stringResource(R.string.stats_last_check_streak, last, counted(R.string.stats_streak, streak)),
        style = NiType.Caption.balanced(),
        textAlign = TextAlign.Center,
        modifier = Modifier.fillMaxWidth(),
    )
}

/** An ICU plural by the rules of the language our texts are in (`ui_language`), which may not be the phone's. */
@Composable
private fun counted(@StringRes pattern: Int, n: Int): String {
    val text = stringResource(pattern)
    val language = stringResource(R.string.ui_language)
    return remember(text, language, n) { MessageFormat(text, Locale.forLanguageTag(language)).format(mapOf("n" to n)) }
}

/** The rows that open the inner pages, and one quiet row to write to us. */
@Composable
private fun NavCard(state: HomeUiState, onOpen: (HomePage) -> Unit, onContact: () -> Unit, modifier: Modifier = Modifier) {
    NiCard(modifier.fillMaxWidth(), contentPadding = PaddingValues(horizontal = 20.dp, vertical = 4.dp)) {
        NiNavRow(
            R.drawable.ic_sliders,
            stringResource(R.string.nav_settings_title),
            stringResource(R.string.nav_settings_subtitle),
            onClick = { onOpen(HomePage.Settings) },
        )
        NiDivider(startIndent = 56.dp)
        NiNavRow(
            R.drawable.ic_lock,
            stringResource(R.string.nav_info_title),
            stringResource(R.string.home_privacy_headline),
            onClick = { onOpen(HomePage.Info) },
        )
        if (state.showContact) {
            NiDivider(startIndent = 56.dp)
            NiNavRow(
                R.drawable.ic_mail,
                stringResource(R.string.contact_title),
                stringResource(R.string.contact_sub),
                onClick = onContact,
            )
        }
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
    onOpenPrivateDns: () -> Unit,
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
                Text(
                    stringResource(R.string.home_sensitivity_intro).noOrphan(),
                    style = NiType.Caption,
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 4.dp),
                )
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
                    NiToggleRow(R.drawable.ic_drop, stringResource(R.string.home_blur_covers),
                        stringResource(R.string.home_blur_covers_sub), state.blurCovers, actions.onBlurCovers)
                    NiDivider(startIndent = 56.dp)
                    NiToggleRow(R.drawable.ic_eye, stringResource(R.string.home_reveal_button),
                        stringResource(R.string.home_reveal_button_sub), state.revealButton, actions.onRevealButton)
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
            Group(stringResource(R.string.dns_group_title)) {
                NiCard(Modifier.fillMaxWidth(), contentPadding = PaddingValues(horizontal = 20.dp, vertical = 4.dp)) {
                    NiNavRow(
                        R.drawable.ic_lock,
                        stringResource(R.string.dns_title),
                        stringResource(R.string.dns_row_sub),
                        onOpenPrivateDns,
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
            if (state.switchedOn) {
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
// Optional Private DNS family filter page (spec 4.2.6)

@Composable
private fun PrivateDnsPage(actions: HomeActions, onBack: () -> Unit) {
    PageColumn(rememberScrollState()) {
        NiPageHeader(stringResource(R.string.dns_title), onBack)
        Spacer(Modifier.height(28.dp))
        Column(verticalArrangement = Arrangement.spacedBy(NiDimens.SectionGap)) {
            Text(stringResource(R.string.dns_intro).noOrphan(), style = NiType.Supporting)
            NiCard(Modifier.fillMaxWidth()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(8.dp).clip(CircleShape).background(NiColors.StatusWarning))
                    Spacer(Modifier.width(12.dp))
                    Text(
                        stringResource(R.string.dns_warn_title),
                        style = NiType.BodyStrong,
                        modifier = Modifier.semantics { heading() },
                    )
                }
                Spacer(Modifier.height(10.dp))
                Text(stringResource(R.string.dns_warn_body).noOrphan(), style = NiType.Supporting)
            }
            Group(stringResource(R.string.dns_steps_title)) {
                NiCard(Modifier.fillMaxWidth()) {
                    DnsStepRow(1, stringResource(R.string.dns_s1_title), stringResource(R.string.dns_s1_sub))
                    Spacer(Modifier.height(20.dp))
                    DnsStepRow(2, stringResource(R.string.dns_s2_title), stringResource(R.string.dns_s2_sub))
                    Spacer(Modifier.height(20.dp))
                    DnsStepRow(3, stringResource(R.string.dns_s3_title), stringResource(R.string.dns_s3_sub))
                    Spacer(Modifier.height(16.dp))
                    ReportBox(stringResource(R.string.dns_host))
                }
            }
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                NiPrimaryButton(
                    text = stringResource(R.string.dns_action_open),
                    onClick = actions.onPrivateDnsOpen,
                    strongHaptic = true,
                )
                NiSecondaryButton(
                    text = stringResource(R.string.dns_action_copy),
                    onClick = actions.onPrivateDnsCopy,
                )
            }
        }
    }
}

@Composable
private fun DnsStepRow(n: Int, title: String, sub: String) {
    Row(verticalAlignment = Alignment.Top) {
        NiNumberBadge(n, lit = true, accent = false)
        Spacer(Modifier.width(16.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = NiType.BodyStrong)
            Text(sub.noOrphan(), style = NiType.Supporting)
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
    content: @Composable ColumnScope.() -> Unit,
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
                    Text(stringResource(R.string.home_about_title), style = NiType.Subheading,
                        modifier = Modifier.weight(1f).semantics { heading() })
                }
                Spacer(Modifier.height(14.dp))
                Text(stringResource(R.string.home_about_note, stringResource(R.string.contact_email)).noOrphan(), style = NiType.Supporting)
            }
            Spacer(Modifier.height(8.dp))
            // Back to the main page, which says that the filter is off now.
            Footer(state, actions, onWithdraw = { actions.onWithdraw(); onBack() })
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
private fun Footer(state: HomeUiState, actions: HomeActions, onWithdraw: () -> Unit) {
    var showLicenses by rememberSaveable { mutableStateOf(false) }
    if (showLicenses) NiDialog(R.string.home_licenses_title, R.string.home_licenses_note, onDismiss = { showLicenses = false }) {
        NiPrimaryButton(stringResource(R.string.ok), onClick = { showLicenses = false })
    }
    var askWithdraw by rememberSaveable { mutableStateOf(false) }
    if (askWithdraw) NiDialog(R.string.withdraw_title, R.string.withdraw_body, onDismiss = { askWithdraw = false }) {
        NiPrimaryButton(stringResource(R.string.withdraw_confirm), onClick = { askWithdraw = false; onWithdraw() })
        NiSecondaryButton(stringResource(R.string.withdraw_keep), onClick = { askWithdraw = false })
    }
    Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
        if (state.showWithdraw)
            NiTextButton(stringResource(R.string.home_withdraw), { askWithdraw = true }, color = NiColors.StatusDanger)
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

/** A dialog in the same dark surfaces (no Material AlertDialog look). A long or large text scrolls, the [buttons] stay. */
@Composable
private fun NiDialog(
    @StringRes title: Int,
    @StringRes body: Int,
    onDismiss: () -> Unit,
    buttons: @Composable ColumnScope.() -> Unit,
) {
    androidx.compose.ui.window.Dialog(onDismissRequest = onDismiss) {
        Column(
            Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(NiDimens.CardRadius))
                .background(NiColors.BgSurfaceElevated)
                .border(1.dp, NiColors.BorderHighlight, RoundedCornerShape(NiDimens.CardRadius))
                .padding(24.dp),
        ) {
            Column(Modifier.weight(1f, fill = false).verticalScroll(rememberScrollState())) {
                Text(stringResource(title), style = NiType.Subheading, modifier = Modifier.semantics { heading() })
                Spacer(Modifier.height(12.dp))
                Text(stringResource(body).noOrphan(), style = NiType.Supporting)
            }
            Spacer(Modifier.height(24.dp))
            Column(verticalArrangement = Arrangement.spacedBy(12.dp), content = buttons)
        }
    }
}
