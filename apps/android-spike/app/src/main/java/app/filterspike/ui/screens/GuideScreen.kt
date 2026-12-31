package app.filterspike.ui.screens

import androidx.annotation.DrawableRes
import androidx.annotation.StringRes
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.filterspike.R
import app.filterspike.ui.components.NiBottomBar
import app.filterspike.ui.components.NiBulletText
import app.filterspike.ui.components.NiCard
import app.filterspike.ui.components.NiIconChip
import app.filterspike.ui.components.NiNumberBadge
import app.filterspike.ui.components.NiPrimaryButton
import app.filterspike.ui.components.NiSecondaryButton
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiType
import app.filterspike.ui.theme.noOrphan

/**
 * What the guide prepares the user for: switching the service on, switching it off and on again (it is on but does not run),
 * the battery setting, and Xiaomi's "Autostart" list.
 */
enum class GuideKind { Accessibility, Restart, Battery, Autostart }

private class GuideStep(@StringRes val title: Int, @StringRes val sub: Int)

private class GuideContent(
    /** Which of the three setup steps this is; null outside the setup. */
    val stepNumber: Int?,
    @StringRes val title: Int,
    @StringRes val intro: Int,
    val steps: List<GuideStep>,
    @DrawableRes val whyIcon: Int,
    @StringRes val whyTitle: Int,
    @StringRes val whyBody: Int,
    @StringRes val open: Int,
    @StringRes val notNow: Int,
)

/** The accessibility page is the same for both of its guides; only the third step differs. */
private fun switchSteps(third: GuideStep, xiaomi: Boolean) = listOf(
    GuideStep(R.string.guide_a11y_s1_title, R.string.guide_a11y_s1_sub),
    GuideStep(R.string.guide_a11y_s2_title, R.string.guide_a11y_s2_sub),
    third,
    GuideStep(R.string.guide_a11y_s4_title, if (xiaomi) R.string.guide_a11y_s4_sub_xiaomi else R.string.guide_a11y_s4_sub),
    GuideStep(R.string.guide_a11y_back_title, R.string.guide_a11y_back_sub),
)

private fun content(kind: GuideKind, xiaomi: Boolean, samsung: Boolean, autostartLeft: Boolean) = when (kind) {
    GuideKind.Accessibility -> GuideContent(
        stepNumber = 2,
        title = R.string.guide_a11y_title,
        intro = R.string.guide_a11y_intro,
        steps = switchSteps(GuideStep(R.string.guide_a11y_s3_title, R.string.guide_a11y_s3_sub), xiaomi),
        whyIcon = R.drawable.ic_lock,
        whyTitle = R.string.guide_a11y_why_title,
        whyBody = R.string.guide_a11y_why_body,
        open = R.string.guide_a11y_open,
        notNow = R.string.guide_not_now,
    )
    GuideKind.Restart -> GuideContent(
        stepNumber = null,
        title = R.string.guide_restart_title,
        intro = R.string.guide_a11y_intro,
        steps = switchSteps(GuideStep(R.string.guide_restart_s3_title, R.string.guide_restart_s3_sub), xiaomi),
        whyIcon = R.drawable.ic_power,
        whyTitle = R.string.guide_restart_why_title,
        whyBody = R.string.guide_restart_why_body,
        open = R.string.guide_a11y_open,
        notNow = R.string.guide_not_now,
    )
    GuideKind.Battery -> GuideContent(
        stepNumber = 3,
        title = R.string.guide_battery_title,
        intro = R.string.guide_battery_intro,
        steps = listOf(
            GuideStep(R.string.guide_battery_s1_title, R.string.guide_battery_s1_sub),
            GuideStep(R.string.guide_battery_s2_title,
                if (samsung) R.string.guide_battery_s2_sub_samsung else R.string.guide_battery_s2_sub),
            GuideStep(R.string.guide_back_title,
                if (autostartLeft) R.string.guide_battery_back_sub_more else R.string.guide_battery_back_sub),
        ),
        whyIcon = R.drawable.ic_power,
        whyTitle = R.string.guide_battery_why_title,
        whyBody = R.string.guide_battery_why_body,
        open = R.string.guide_battery_open,
        notNow = R.string.action_later,
    )
    GuideKind.Autostart -> GuideContent(
        stepNumber = 3,
        title = R.string.guide_autostart_title,
        intro = R.string.guide_autostart_intro,
        steps = listOf(
            GuideStep(R.string.guide_autostart_s1_title, R.string.guide_autostart_s1_sub),
            GuideStep(R.string.guide_autostart_s2_title, R.string.guide_autostart_s2_sub),
            GuideStep(R.string.guide_back_title, R.string.guide_battery_back_sub),
        ),
        whyIcon = R.drawable.ic_power,
        whyTitle = R.string.guide_autostart_why_title,
        whyBody = R.string.guide_autostart_why_body,
        open = R.string.guide_autostart_open,
        notNow = R.string.action_later,
    )
}

/**
 * Shown right before a system settings screen opens: in plain, gentle words, exactly what to tap there
 * (numbered), why it is needed, and why Android's own warning sounds scarier than it is. Strings may
 * carry `%1$s` = [serviceLabel] (the name the user looks for in the settings list). [inSetup]: the user is on the way
 * through the three setup steps, so the guide says which one this is. [autostartLeft]: Xiaomi's second switch is still off.
 */
@Composable
fun GuideScreen(
    kind: GuideKind,
    serviceLabel: String,
    inSetup: Boolean,
    xiaomi: Boolean,
    autostartLeft: Boolean,
    onOpen: () -> Unit,
    onNotNow: () -> Unit,
    samsung: Boolean = false,
) {
    val c = content(kind, xiaomi, samsung, autostartLeft)
    Column(Modifier.fillMaxSize().safeDrawingPadding()) {
        Column(
            Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = NiDimens.ScreenPadding)
                .padding(top = 32.dp, bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            if (inSetup && c.stepNumber != null) Text(
                stringResource(R.string.guide_step_of, c.stepNumber, 3),
                style = NiType.Label.copy(color = NiColors.TecheletLight),
                modifier = Modifier
                    .clip(CircleShape)
                    .background(NiColors.BgSurfaceElevated)
                    .border(1.dp, NiColors.BorderSubtle, CircleShape)
                    .padding(horizontal = 14.dp, vertical = 6.dp),
            )
            Text(
                stringResource(c.title),
                style = NiType.Headline,
                modifier = Modifier.semantics { heading() },
            )
            Text(
                stringResource(c.intro).noOrphan(),
                style = NiType.Body.copy(fontSize = 16.sp, lineHeight = 25.sp),
            )
            Spacer(Modifier.height(4.dp))
            NiCard(Modifier.fillMaxWidth()) {
                c.steps.forEachIndexed { i, s ->
                    if (i > 0) Spacer(Modifier.height(20.dp))
                    Row(verticalAlignment = Alignment.Top) {
                        NiNumberBadge(i + 1, lit = true)
                        Spacer(Modifier.width(16.dp))
                        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            Text(stringResource(s.title, serviceLabel), style = NiType.BodyStrong)
                            Text(stringResource(s.sub, serviceLabel).noOrphan(), style = NiType.Supporting)
                        }
                    }
                }
            }
            // The reassurance: the one card with the techelet border, like the disclosure's promise.
            NiCard(isActive = true, modifier = Modifier.fillMaxWidth()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    NiIconChip(c.whyIcon, accent = true)
                    Spacer(Modifier.width(16.dp))
                    Text(
                        stringResource(c.whyTitle),
                        style = NiType.Subheading,
                        modifier = Modifier.semantics { heading() },
                    )
                }
                Spacer(Modifier.height(16.dp))
                NiBulletText(stringResource(c.whyBody), style = NiType.Body, dotColor = NiColors.TecheletLight)
            }
        }
        NiBottomBar {
            NiPrimaryButton(stringResource(c.open), onClick = onOpen, strongHaptic = true)
            NiSecondaryButton(stringResource(c.notNow), onClick = onNotNow)
        }
    }
}
