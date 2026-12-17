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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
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
import app.filterspike.ui.components.NiPrimaryButton
import app.filterspike.ui.components.NiSecondaryButton
import app.filterspike.ui.components.NiToggleRow
import app.filterspike.ui.components.NiDivider
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiType
import app.filterspike.ui.theme.noOrphan

private class Section(@StringRes val title: Int, @StringRes val body: Int, @DrawableRes val icon: Int)

private val sections = listOf(
    Section(R.string.disclosure_collect_title, R.string.disclosure_collect_body, R.drawable.ic_phone),
    Section(R.string.disclosure_use_title, R.string.disclosure_use_body, R.drawable.ic_chip),
    Section(R.string.disclosure_not_title, R.string.disclosure_not_body, R.drawable.ic_lock),
    Section(R.string.disclosure_off_title, R.string.disclosure_off_body, R.drawable.ic_power),
)

/**
 * Prominent disclosure (Play User Data policy for the AccessibilityService API, spec 8.4.2): the full
 * `disclosure_*` text, then an explicit agree. The buttons stay pinned under the scrolling text.
 * [showMetrics]: the separate choice for aggregated metrics (spec 6.2.8), on by default (user, 17 Dec 2026), the user may turn it off;
 * [onAgree] gets that choice.
 */
@Composable
fun DisclosureScreen(showMetrics: Boolean, onAgree: (metrics: Boolean) -> Unit, onDecline: () -> Unit) {
    var metrics by rememberSaveable { mutableStateOf(true) }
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
                stringResource(R.string.disclosure_chip),
                style = NiType.Label.copy(color = NiColors.StatusWarning),
                modifier = Modifier
                    .clip(CircleShape)
                    .background(NiColors.BgSurfaceElevated)
                    .border(1.dp, NiColors.BorderSubtle, CircleShape)
                    .padding(horizontal = 14.dp, vertical = 6.dp),
            )
            Text(
                stringResource(R.string.disclosure_title),
                style = NiType.Headline,
                modifier = Modifier.semantics { heading() },
            )
            Text(stringResource(R.string.disclosure_intro).noOrphan(), style = NiType.Body.copy(fontSize = 16.sp, lineHeight = 25.sp))
            Spacer(Modifier.height(8.dp))
            sections.forEach { s ->
                // "What does not happen" is the promise: the one card with the techelet border.
                val promise = s.title == R.string.disclosure_not_title
                NiCard(isActive = promise, modifier = Modifier.fillMaxWidth()) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        NiIconChip(s.icon, accent = promise)
                        Spacer(Modifier.width(16.dp))
                        Text(
                            stringResource(s.title),
                            style = NiType.Subheading,
                            modifier = Modifier.semantics { heading() },
                        )
                    }
                    Spacer(Modifier.height(16.dp))
                    // The "•" lines of the text become list rows; the words stay exactly the string's.
                    NiBulletText(
                        stringResource(s.body),
                        style = NiType.Body,
                        dotColor = if (promise) NiColors.TecheletLight else NiColors.TextTertiary,
                    )
                }
            }
            if (showMetrics) {
                NiCard(modifier = Modifier.fillMaxWidth()) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        NiIconChip(R.drawable.ic_chip)
                        Spacer(Modifier.width(16.dp))
                        Text(
                            stringResource(R.string.disclosure_metrics_title),
                            style = NiType.Subheading,
                            modifier = Modifier.semantics { heading() },
                        )
                    }
                    Spacer(Modifier.height(16.dp))
                    NiBulletText(stringResource(R.string.disclosure_metrics_body), style = NiType.Body)
                    Spacer(Modifier.height(8.dp))
                    NiDivider()
                    NiToggleRow(
                        R.drawable.ic_sliders,
                        stringResource(R.string.disclosure_metrics_toggle),
                        stringResource(R.string.disclosure_metrics_toggle_sub),
                        metrics,
                        { metrics = it },
                    )
                }
            }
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
            NiPrimaryButton(stringResource(R.string.disclosure_agree), onClick = { onAgree(showMetrics && metrics) }, strongHaptic = true)
            NiSecondaryButton(stringResource(R.string.disclosure_decline), onClick = onDecline)
        }
    }
}
