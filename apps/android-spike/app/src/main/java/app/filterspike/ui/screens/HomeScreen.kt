package app.filterspike.ui.screens

import androidx.annotation.StringRes
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateIntAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.expandVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import app.filterspike.R
import app.filterspike.ui.components.NiCard
import app.filterspike.ui.components.NiHeroEmblem
import app.filterspike.ui.components.NiIconChip
import app.filterspike.ui.components.NiNumberBadge
import app.filterspike.ui.components.NiPrimaryButton
import app.filterspike.ui.components.NiSecondaryButton
import app.filterspike.ui.components.NiSectionTitle
import app.filterspike.ui.components.NiSegmented
import app.filterspike.ui.components.NiStatusPill
import app.filterspike.ui.components.NiTextButton
import app.filterspike.ui.components.NiToggleRow
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiMotion
import app.filterspike.ui.theme.NiType
import kotlinx.coroutines.delay

/** Where the filter stands, in the order the home screen checks it. */
enum class FilterStatus { NoConsent, ServiceOff, ServiceKilled, Running }

/** Everything the home screen shows. Built by HomeActivity from Prefs, Stats and the service. */
data class HomeUiState(
    val status: FilterStatus,
    val level: Int,
    val coveredToday: Int,
    val streak: Int,
    val batteryRestricted: Boolean,
    val showWithdraw: Boolean,
    val showPrivacyPolicy: Boolean,
    val showSpikePanel: Boolean,
    val blockMen: Boolean,
    val blurCovers: Boolean,
    val autoSkip: Boolean,
    val veilMode: Int,
    val versionName: String,
)

/** What the home screen can ask for. HomeActivity wires each one to the same calls as before. */
class HomeActions(
    val onMainAction: () -> Unit,
    val onTurnOff: () -> Unit,
    val onBatterySettings: () -> Unit,
    val onLevel: (Int) -> Unit,
    val onBlockMen: (Boolean) -> Unit,
    val onBlurCovers: (Boolean) -> Unit,
    val onAutoSkip: (Boolean) -> Unit,
    val onVeilMode: (Int) -> Unit,
    val onPrivacyPolicy: () -> Unit,
    val onWithdraw: () -> Unit,
    val onSpikePanel: () -> Unit,
)

private val levelTitles = listOf(0, R.string.level_1_title, R.string.level_2_title,
    R.string.level_3_title, R.string.level_4_title)
private val levelDescs = listOf(0, R.string.level_1_desc, R.string.level_2_desc,
    R.string.level_3_desc, R.string.level_4_desc)
private val veilNotes = listOf(R.string.veil_note_off, R.string.veil_note_smart, R.string.veil_note_always)

/**
 * Launcher screen: the lens with the filter's status, the setup steps while it is off, today's
 * numbers, level, options, the scroll cover, privacy and the footer. [flavorSlot] hosts the
 * collector's report card (plain Views) above the footer; empty in other flavors.
 */
@Composable
fun HomeScreen(
    state: HomeUiState,
    actions: HomeActions,
    playIntro: Boolean,
    flavorSlot: @Composable () -> Unit = {},
) {
    val running = state.status == FilterStatus.Running
    // First open: the lens starts paused and lights up a moment later; afterwards it follows the status.
    // playIntro turns true once, in onResume after the welcome closes (before the next frame).
    var introDone by rememberSaveable { mutableStateOf(true) }
    LaunchedEffect(playIntro) {
        if (playIntro) { introDone = false; delay(900); introDone = true }
    }

    Column(
        Modifier
            .fillMaxSize()
            // Content scrolls under nothing: it stops at the status bar and ends above the nav bar.
            .statusBarsPadding()
            .verticalScroll(rememberScrollState())
            .navigationBarsPadding()
            .padding(horizontal = NiDimens.ScreenPadding)
            .padding(top = 12.dp, bottom = 40.dp),
    ) {
        TopRow(state.status)
        Spacer(Modifier.height(16.dp))
        NiHeroEmblem(
            isProtected = running && introDone,
            modifier = Modifier.align(Alignment.CenterHorizontally),
            contentDescription = stringResource(statusTitle(state.status)),
        )
        Spacer(Modifier.height(8.dp))
        StatusBlock(state, actions)

        Spacer(Modifier.height(32.dp))
        Column(verticalArrangement = Arrangement.spacedBy(NiDimens.SectionGap)) {
            AnimatedVisibility(
                visible = state.batteryRestricted,
                enter = fadeIn(NiMotion.default()) + expandVertically(NiMotion.default()),
                exit = fadeOut(NiMotion.default()) + shrinkVertically(NiMotion.default()),
            ) { BatteryCard(actions.onBatterySettings) }
            StatsCard(state.coveredToday, state.streak, active = running)
            LevelSection(state.level, actions.onLevel)
            OptionsSection(state, actions)
            VeilSection(state.veilMode, actions.onVeilMode)
            PrivacyCard(state.showPrivacyPolicy, actions.onPrivacyPolicy)
            NiCard(Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.home_beta_title), style = NiType.Subheading)
                Spacer(Modifier.height(8.dp))
                Text(stringResource(R.string.home_beta_note), style = NiType.Supporting)
            }
            flavorSlot()
            Footer(state, actions)
        }
    }
}

@StringRes
private fun statusTitle(s: FilterStatus) = when (s) {
    FilterStatus.NoConsent -> R.string.status_no_consent_title
    FilterStatus.ServiceOff -> R.string.status_service_off_title
    FilterStatus.ServiceKilled -> R.string.status_service_killed_title
    FilterStatus.Running -> R.string.status_on_title
}

@Composable
private fun TopRow(status: FilterStatus) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(
            stringResource(R.string.app_name),
            style = NiType.Label.copy(color = NiColors.TextTertiary),
            modifier = Modifier.weight(1f),
        )
        NiStatusPill(
            label = stringResource(
                when (status) {
                    FilterStatus.Running -> R.string.status_pill_on
                    FilterStatus.NoConsent -> R.string.status_pill_off
                    else -> R.string.status_pill_action
                }
            ),
            isActive = status == FilterStatus.Running,
            warning = status == FilterStatus.ServiceOff || status == FilterStatus.ServiceKilled,
        )
    }
}

@Composable
private fun StatusBlock(state: HomeUiState, actions: HomeActions) {
    val serviceLabel = stringResource(R.string.service_label)
    AnimatedContent(
        targetState = state.status,
        transitionSpec = {
            (fadeIn(NiMotion.default()) + scaleIn(NiMotion.default(), initialScale = 0.97f))
                .togetherWith(fadeOut(NiMotion.default()))
        },
        label = "status",
    ) { status ->
        Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(
                stringResource(statusTitle(status)),
                style = NiType.Headline,
                textAlign = TextAlign.Center,
                modifier = Modifier.semantics { heading() },
            )
            Spacer(Modifier.height(8.dp))
            when (status) {
                FilterStatus.Running -> {
                    Text(
                        stringResource(R.string.status_level, state.level, stringResource(levelTitles[state.level])),
                        style = NiType.Body,
                        textAlign = TextAlign.Center,
                    )
                    Spacer(Modifier.height(4.dp))
                    Text(
                        stringResource(R.string.off_anytime),
                        style = NiType.Supporting.copy(color = NiColors.TextTertiary),
                        textAlign = TextAlign.Center,
                    )
                }
                FilterStatus.ServiceKilled -> Text(
                    stringResource(R.string.status_service_killed, serviceLabel),
                    style = NiType.Body,
                    textAlign = TextAlign.Center,
                )
                else -> Text(stringResource(R.string.setup_intro), style = NiType.Body, textAlign = TextAlign.Center)
            }

            if (status == FilterStatus.NoConsent || status == FilterStatus.ServiceOff) {
                Spacer(Modifier.height(24.dp))
                SetupSteps(current = if (status == FilterStatus.NoConsent) 1 else 2, serviceLabel = serviceLabel)
            }

            Spacer(Modifier.height(24.dp))
            if (status == FilterStatus.Running) {
                NiSecondaryButton(stringResource(R.string.action_turn_off), onClick = actions.onTurnOff)
            } else {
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

/** The two setup steps. Done steps get the techelet badge, the current one white, later ones grey. */
@Composable
private fun SetupSteps(current: Int, serviceLabel: String) {
    NiCard(Modifier.fillMaxWidth()) {
        StepRow(1, current, stringResource(R.string.step_consent_title), stringResource(R.string.step_consent_sub))
        Spacer(Modifier.height(16.dp))
        StepRow(
            2, current, stringResource(R.string.step_enable_title),
            if (current >= 2) stringResource(R.string.enable_steps, serviceLabel)
            else stringResource(R.string.step_enable_sub),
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
                style = NiType.Body.copy(
                    color = if (n <= current) NiColors.TextPrimary else NiColors.TextSecondary,
                    fontWeight = FontWeight.SemiBold,
                ),
            )
            Text(sub, style = NiType.Supporting)
        }
    }
}

@Composable
private fun BatteryCard(onOpen: () -> Unit) {
    NiCard(Modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(8.dp).clip(CircleShape).background(NiColors.StatusWarning))
            Spacer(Modifier.width(12.dp))
            Text(stringResource(R.string.battery_title), style = NiType.Subheading)
        }
        Spacer(Modifier.height(8.dp))
        Text(stringResource(R.string.battery_body), style = NiType.Supporting)
        Spacer(Modifier.height(16.dp))
        NiSecondaryButton(stringResource(R.string.battery_action), onClick = onOpen)
    }
}

/** Today's two numbers, rolling up when they change. Inter-style tabular numerals, metallic. */
@Composable
private fun StatsCard(covered: Int, streak: Int, active: Boolean) {
    NiCard(Modifier.fillMaxWidth(), isActive = active) {
        Row(Modifier.fillMaxWidth().height(IntrinsicSize.Min)) {
            Metric(covered, stringResource(R.string.stats_covered_today), Modifier.weight(1f))
            Box(Modifier.width(1.dp).fillMaxHeight().background(NiColors.DividerSubtle))
            Metric(streak, stringResource(R.string.stats_streak), Modifier.weight(1f))
        }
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
        Spacer(Modifier.height(4.dp))
        Text(label, style = NiType.Label)
    }
}

@Composable
private fun LevelSection(level: Int, onLevel: (Int) -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        NiSectionTitle(stringResource(R.string.home_level_title), trailing = stringResource(R.string.home_level_hint))
        for (row in listOf(1 to 2, 3 to 4)) {
            Row(Modifier.fillMaxWidth().height(IntrinsicSize.Min), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                LevelTile(row.first, level == row.first, Modifier.weight(1f)) { onLevel(row.first) }
                LevelTile(row.second, level == row.second, Modifier.weight(1f)) { onLevel(row.second) }
            }
        }
    }
}

@Composable
private fun LevelTile(level: Int, selected: Boolean, modifier: Modifier, onClick: () -> Unit) {
    NiCard(
        modifier = modifier.fillMaxHeight().semantics(mergeDescendants = true) { this.selected = selected },
        isActive = selected,
        onClick = if (selected) null else onClick,
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            NiNumberBadge(level, lit = selected)
            Spacer(Modifier.weight(1f))
            if (level == 2) {
                Text(
                    stringResource(R.string.level_recommended),
                    style = NiType.Label.copy(color = NiColors.TextSecondary),
                    modifier = Modifier
                        .clip(CircleShape)
                        .background(NiColors.BgSurfaceMuted)
                        .padding(horizontal = 10.dp, vertical = 2.dp),
                )
            }
        }
        Spacer(Modifier.height(12.dp))
        Text(
            stringResource(levelTitles[level]),
            style = NiType.Body.copy(
                color = if (selected) NiColors.TextPrimary else NiColors.TextSecondary,
                fontWeight = FontWeight.SemiBold,
            ),
        )
        Spacer(Modifier.height(4.dp))
        Text(stringResource(levelDescs[level]), style = NiType.Supporting.copy(color = NiColors.TextTertiary))
    }
}

@Composable
private fun OptionsSection(state: HomeUiState, actions: HomeActions) {
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        NiSectionTitle(stringResource(R.string.home_options_title))
        NiCard(Modifier.fillMaxWidth()) {
            NiToggleRow(R.drawable.ic_person, stringResource(R.string.home_block_men),
                stringResource(R.string.home_block_men_sub), state.blockMen, actions.onBlockMen)
            Divider()
            NiToggleRow(R.drawable.ic_drop, stringResource(R.string.home_blur_covers),
                stringResource(R.string.home_blur_covers_sub), state.blurCovers, actions.onBlurCovers)
            Divider()
            NiToggleRow(R.drawable.ic_skip, stringResource(R.string.home_auto_skip),
                stringResource(R.string.home_auto_skip_sub), state.autoSkip, actions.onAutoSkip)
        }
    }
}

@Composable
private fun Divider() {
    Box(Modifier.fillMaxWidth().height(1.dp).background(NiColors.DividerSubtle))
}

@Composable
private fun VeilSection(mode: Int, onMode: (Int) -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        NiSectionTitle(stringResource(R.string.home_veil_title))
        NiSegmented(
            options = listOf(
                stringResource(R.string.home_veil_off),
                stringResource(R.string.home_veil_smart),
                stringResource(R.string.home_veil_always),
            ),
            selected = mode,
            onSelect = onMode,
        )
        AnimatedContent(
            targetState = mode,
            transitionSpec = { fadeIn(NiMotion.default()).togetherWith(fadeOut(NiMotion.default())) },
            label = "veilNote",
        ) { m ->
            Text(
                stringResource(veilNotes[m]),
                style = NiType.Supporting,
                modifier = Modifier.fillMaxWidth().padding(horizontal = 4.dp),
            )
        }
    }
}

@Composable
private fun PrivacyCard(showPolicy: Boolean, onPolicy: () -> Unit) {
    NiCard(Modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            NiIconChip(R.drawable.ic_lock)
            Spacer(Modifier.width(16.dp))
            Text(stringResource(R.string.home_privacy_headline), style = NiType.Subheading, modifier = Modifier.weight(1f))
        }
        Spacer(Modifier.height(12.dp))
        Text(stringResource(R.string.home_privacy_note), style = NiType.Supporting)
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
        Spacer(Modifier.height(8.dp))
        // Isolate the Latin version string (FSI ... PDI) so it doesn't reorder inside the RTL sentence,
        // whatever the phone's own locale is.
        Text(
            stringResource(R.string.home_version, "\u2068${state.versionName}\u2069"),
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
            Text(stringResource(body), style = NiType.Supporting)
            Spacer(Modifier.height(24.dp))
            NiPrimaryButton(stringResource(R.string.ok), onClick = onDismiss)
        }
    }
}
