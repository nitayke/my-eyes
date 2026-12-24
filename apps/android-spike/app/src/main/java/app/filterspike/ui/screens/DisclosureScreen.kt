package app.filterspike.ui.screens

import androidx.annotation.DrawableRes
import androidx.annotation.StringRes
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.filterspike.R
import app.filterspike.ui.components.NiBulletText
import app.filterspike.ui.components.NiCard
import app.filterspike.ui.components.NiIconChip
import app.filterspike.ui.components.NiPrimaryButton
import app.filterspike.ui.components.NiSecondaryButton
import app.filterspike.ui.components.NiToggleRow
import app.filterspike.ui.components.tactileClick
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiMotion
import app.filterspike.ui.theme.NiType
import app.filterspike.ui.theme.noOrphan

/**
 * Prominent disclosure (Play User Data policy for the AccessibilityService API, spec 8.4.2): what the
 * service sees and why, what leaves the phone (the one place setup explains it), and the rest, then an
 * explicit agree. It only mentions the statistics as a separate choice: Google does not allow the accessibility
 * disclosure to be combined with another one, so [MetricsChoiceScreen] follows it.
 */
@Composable
fun DisclosureScreen(onAgree: () -> Unit, onDecline: () -> Unit) {
    ConsentPage(
        title = R.string.disclosure_title,
        buttons = {
            NiPrimaryButton(stringResource(R.string.disclosure_agree), onClick = onAgree, strongHaptic = true)
            NiSecondaryButton(stringResource(R.string.disclosure_decline), onClick = onDecline)
        },
    ) {
        Text(stringResource(R.string.disclosure_intro).noOrphan(), style = NiType.Body.copy(fontSize = 16.sp, lineHeight = 25.sp))
        Spacer(Modifier.height(8.dp))
        DisclosureCard(R.drawable.ic_phone, R.string.disclosure_collect_title, R.string.disclosure_collect_body)
        // What leaves the phone is the promise: the one card with the techelet border.
        DisclosureCard(R.drawable.ic_lock, R.string.disclosure_leaves_title, R.string.disclosure_leaves_body, promise = true)
        DisclosureCard(R.drawable.ic_power, R.string.disclosure_control_title, R.string.disclosure_control_body)
    }
}

/**
 * The separate choice for aggregated metrics (spec 6.2.8), on by default (user, 17 Dec 2026), the user may turn it
 * off; [onContinue] gets that choice. The summary is always visible, only the field-by-field details are folded.
 */
@Composable
fun MetricsChoiceScreen(onContinue: (metrics: Boolean) -> Unit) {
    var metrics by rememberSaveable { mutableStateOf(true) }
    var details by rememberSaveable { mutableStateOf(false) }
    ConsentPage(
        title = R.string.disclosure_metrics_title,
        buttons = {
            NiPrimaryButton(stringResource(R.string.disclosure_metrics_continue), onClick = { onContinue(metrics) }, strongHaptic = true)
        },
    ) {
        Text(stringResource(R.string.disclosure_metrics_summary).noOrphan(), style = NiType.Body)
        NiCard(Modifier.fillMaxWidth()) {
            NiToggleRow(
                R.drawable.ic_sliders,
                stringResource(R.string.disclosure_metrics_toggle),
                stringResource(R.string.disclosure_metrics_toggle_sub),
                metrics,
                { metrics = it },
            )
            DetailsRow(details) { details = !details }
            AnimatedVisibility(
                visible = details,
                enter = fadeIn(NiMotion.default()) + expandVertically(NiMotion.default()),
                exit = fadeOut(NiMotion.default()) + shrinkVertically(NiMotion.default()),
            ) {
                NiBulletText(
                    stringResource(R.string.disclosure_metrics_body),
                    style = NiType.Supporting,
                    modifier = Modifier.padding(top = 8.dp),
                )
            }
        }
    }
}

/** The page both screens share: step label, title, scrolling [content], and [buttons] pinned under it. */
@Composable
private fun ConsentPage(@StringRes title: Int, buttons: @Composable () -> Unit, content: @Composable () -> Unit) {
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
                stringResource(R.string.guide_step_of, 1, 3),
                style = NiType.Label.copy(color = NiColors.TecheletLight),
                modifier = Modifier
                    .clip(CircleShape)
                    .background(NiColors.BgSurfaceElevated)
                    .border(1.dp, NiColors.BorderSubtle, CircleShape)
                    .padding(horizontal = 14.dp, vertical = 6.dp),
            )
            Text(
                stringResource(title),
                style = NiType.Headline,
                modifier = Modifier.semantics { heading() },
            )
            content()
        }
        Column(
            Modifier
                .fillMaxWidth()
                // The text fades into the black above the buttons instead of being cut by a hard edge.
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
            buttons()
        }
    }
}

@Composable
private fun DisclosureCard(
    @DrawableRes icon: Int,
    @StringRes title: Int,
    @StringRes body: Int,
    promise: Boolean = false,
) {
    NiCard(isActive = promise, modifier = Modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            NiIconChip(icon, accent = promise)
            Spacer(Modifier.width(16.dp))
            Text(stringResource(title), style = NiType.Subheading, modifier = Modifier.semantics { heading() })
        }
        Spacer(Modifier.height(16.dp))
        // The "•" lines of the text become list rows; the words stay exactly the string's.
        NiBulletText(stringResource(body), style = NiType.Body)
    }
}

/** One quiet line with a chevron that folds and unfolds the statistics details. */
@Composable
private fun DetailsRow(open: Boolean, onClick: () -> Unit) {
    val turn by animateFloatAsState(if (open) 180f else 0f, NiMotion.default(), label = "detailsChevron")
    Row(
        Modifier.fillMaxWidth().heightIn(min = 44.dp).tactileClick(onClick = onClick),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(stringResource(R.string.disclosure_metrics_details), style = NiType.Supporting, modifier = Modifier.weight(1f))
        Icon(
            painter = painterResource(R.drawable.ic_chevron_down),
            contentDescription = null,
            tint = NiColors.TextTertiary,
            modifier = Modifier.size(20.dp).rotate(turn),
        )
    }
}
