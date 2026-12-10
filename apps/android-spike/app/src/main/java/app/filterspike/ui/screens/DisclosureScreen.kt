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
import app.filterspike.R
import app.filterspike.ui.components.NiCard
import app.filterspike.ui.components.NiIconChip
import app.filterspike.ui.components.NiPrimaryButton
import app.filterspike.ui.components.NiSecondaryButton
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiType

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
 */
@Composable
fun DisclosureScreen(onAgree: () -> Unit, onDecline: () -> Unit) {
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
            Text(stringResource(R.string.disclosure_intro), style = NiType.Ambient)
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
                    Spacer(Modifier.height(12.dp))
                    Text(stringResource(s.body), style = NiType.Body)
                }
            }
        }
        Column(
            Modifier
                .fillMaxWidth()
                .background(NiColors.BgPureBlack)
                .padding(horizontal = NiDimens.ScreenPadding, vertical = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            NiPrimaryButton(stringResource(R.string.disclosure_agree), onClick = onAgree, strongHaptic = true)
            NiSecondaryButton(stringResource(R.string.disclosure_decline), onClick = onDecline)
        }
    }
}
