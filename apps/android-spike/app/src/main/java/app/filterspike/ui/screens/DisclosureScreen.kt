package app.filterspike.ui.screens

import androidx.annotation.DrawableRes
import androidx.annotation.StringRes
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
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
import app.filterspike.ui.components.NiPrimaryButton
import app.filterspike.ui.components.NiSecondaryButton
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiType
import app.filterspike.ui.theme.noOrphan

/**
 * Prominent disclosure (Play User Data policy for the AccessibilityService API, spec 8.4.2): what the
 * service sees and why, every data type that is collected through it and sent with consent (Google rejected 0.6.3 for not naming
 * them here, 29 Dec 2026), what never leaves the phone, and the rest, then an explicit agree. The consent to send is a page of its
 * own right after it, [MetricsConsentScreen].
 */
@Composable
fun DisclosureScreen(inSetup: Boolean, onAgree: () -> Unit, onDecline: () -> Unit) {
    ConsentPage(
        title = R.string.disclosure_title,
        inSetup = inSetup,
        buttons = {
            NiPrimaryButton(stringResource(R.string.disclosure_agree), onClick = onAgree, strongHaptic = true)
            NiSecondaryButton(stringResource(R.string.disclosure_decline), onClick = onDecline)
        },
    ) {
        Text(stringResource(R.string.disclosure_intro).noOrphan(), style = NiType.Body.copy(fontSize = 16.sp, lineHeight = 25.sp))
        Spacer(Modifier.height(8.dp))
        DisclosureCard(R.drawable.ic_phone, R.string.disclosure_collect_title, R.string.disclosure_collect_body)
        DisclosureCard(R.drawable.ic_sliders, R.string.disclosure_data_title, R.string.disclosure_data_intro,
            R.string.disclosure_data_list, R.string.disclosure_data_note)
        // What stays on the phone is the promise: the one card with the techelet border.
        DisclosureCard(R.drawable.ic_lock, R.string.disclosure_leaves_title, R.string.disclosure_leaves_body, promise = true)
        DisclosureCard(R.drawable.ic_power, R.string.disclosure_control_title, R.string.disclosure_control_body)
    }
}

/**
 * The consent for the statistics (spec 6.2.8): nothing is on in advance, sharing starts only with [onAgree] (user, 29 Dec 2026).
 * Everything that is sent is on the page, nothing folded.
 */
@Composable
fun MetricsConsentScreen(inSetup: Boolean, onAgree: () -> Unit, onDecline: () -> Unit) {
    ConsentPage(
        title = R.string.disclosure_metrics_title,
        inSetup = inSetup,
        buttons = {
            NiPrimaryButton(stringResource(R.string.disclosure_metrics_agree), onClick = onAgree, strongHaptic = true)
            NiSecondaryButton(stringResource(R.string.disclosure_metrics_decline), onClick = onDecline)
        },
    ) {
        Text(stringResource(R.string.disclosure_metrics_summary).noOrphan(), style = NiType.Body.copy(fontSize = 16.sp, lineHeight = 25.sp))
        DisclosureCard(R.drawable.ic_sliders, R.string.disclosure_metrics_list_title, R.string.disclosure_data_list)
        NiBulletText(stringResource(R.string.disclosure_metrics_body), style = NiType.Body)
    }
}

/**
 * The page both screens share: step label (only on the way through the setup, not when someone agrees again), title, scrolling
 * [content], and [buttons] pinned under it.
 */
@Composable
private fun ConsentPage(
    @StringRes title: Int,
    inSetup: Boolean,
    buttons: @Composable ColumnScope.() -> Unit,
    content: @Composable () -> Unit,
) {
    Column(Modifier.fillMaxSize().safeDrawingPadding()) {
        Column(
            Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = NiDimens.ScreenPadding)
                .padding(top = 32.dp, bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            if (inSetup) Text(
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
        NiBottomBar(content = buttons)
    }
}

@Composable
private fun DisclosureCard(
    @DrawableRes icon: Int,
    @StringRes title: Int,
    @StringRes vararg body: Int,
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
        NiBulletText(body.map { stringResource(it) }.joinToString("\n"), style = NiType.Body)
    }
}
