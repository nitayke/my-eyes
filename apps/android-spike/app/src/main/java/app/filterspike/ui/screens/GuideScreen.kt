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
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.filterspike.R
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

/** Which system settings screen the guide prepares the user for. */
enum class GuideKind { Accessibility, Battery }

private class GuideStep(@StringRes val title: Int, @StringRes val sub: Int)

private class GuideContent(
    val stepNumber: Int,
    @StringRes val title: Int,
    @StringRes val intro: Int,
    val steps: List<GuideStep>,
    @DrawableRes val whyIcon: Int,
    @StringRes val whyTitle: Int,
    @StringRes val whyBody: Int,
    @StringRes val open: Int,
    @StringRes val notNow: Int,
)

private fun content(kind: GuideKind) = when (kind) {
    GuideKind.Accessibility -> GuideContent(
        stepNumber = 2,
        title = R.string.guide_a11y_title,
        intro = R.string.guide_a11y_intro,
        steps = listOf(
            GuideStep(R.string.guide_a11y_s1_title, R.string.guide_a11y_s1_sub),
            GuideStep(R.string.guide_a11y_s2_title, R.string.guide_a11y_s2_sub),
            GuideStep(R.string.guide_a11y_s3_title, R.string.guide_a11y_s3_sub),
            GuideStep(R.string.guide_a11y_s4_title, R.string.guide_a11y_s4_sub),
            GuideStep(R.string.guide_a11y_back_title, R.string.guide_a11y_back_sub),
        ),
        whyIcon = R.drawable.ic_lock,
        whyTitle = R.string.guide_a11y_why_title,
        whyBody = R.string.guide_a11y_why_body,
        open = R.string.guide_a11y_open,
        notNow = R.string.guide_not_now,
    )
    GuideKind.Battery -> GuideContent(
        stepNumber = 3,
        title = R.string.guide_battery_title,
        intro = R.string.guide_battery_intro,
        steps = listOf(
            GuideStep(R.string.guide_battery_s1_title, R.string.guide_battery_s1_sub),
            GuideStep(R.string.guide_battery_s2_title, R.string.guide_battery_s2_sub),
            GuideStep(R.string.guide_battery_s3_title, R.string.guide_battery_s3_sub),
            GuideStep(R.string.guide_back_title, R.string.guide_battery_back_sub),
        ),
        whyIcon = R.drawable.ic_power,
        whyTitle = R.string.guide_battery_why_title,
        whyBody = R.string.guide_battery_why_body,
        open = R.string.guide_battery_open,
        notNow = R.string.action_later,
    )
}

/**
 * Shown right before a system settings screen opens: in plain, gentle words, exactly what to tap there
 * (numbered), why it is needed, and why Android's own warning sounds scarier than it is. Strings may
 * carry `%1$s` = [serviceLabel] (the name the user looks for in the settings list).
 */
@Composable
fun GuideScreen(kind: GuideKind, serviceLabel: String, onOpen: () -> Unit, onNotNow: () -> Unit) {
    val c = content(kind)
    Column(Modifier.fillMaxSize().safeDrawingPadding()) {
        Column(
            Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = NiDimens.ScreenPadding)
                .padding(top = 32.dp, bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Text(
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
        Column(
            Modifier
                .fillMaxWidth()
                .drawBehind {
                    val fade = 32.dp.toPx()
                    drawRect(
                        Brush.verticalGradient(listOf(Color.Transparent, NiColors.BgPureBlack), startY = -fade, endY = 0f),
                        topLeft = Offset(0f, -fade),
                        size = Size(size.width, fade),
                    )
                }
                .background(NiColors.BgPureBlack)
                .padding(horizontal = NiDimens.ScreenPadding, vertical = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            NiPrimaryButton(stringResource(c.open), onClick = onOpen, strongHaptic = true)
            NiSecondaryButton(stringResource(c.notNow), onClick = onNotNow)
        }
    }
}
