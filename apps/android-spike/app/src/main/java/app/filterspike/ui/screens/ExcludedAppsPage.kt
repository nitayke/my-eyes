package app.filterspike.ui.screens

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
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
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.toggleableState
import androidx.compose.ui.state.ToggleableState
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import app.filterspike.R
import app.filterspike.ui.components.NiDivider
import app.filterspike.ui.components.NiPageHeader
import app.filterspike.ui.components.NiSectionTitle
import app.filterspike.ui.components.NiTextButton
import app.filterspike.ui.components.NiToggle
import app.filterspike.ui.components.tactileClick
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiType
import app.filterspike.ui.theme.noOrphan

/** One launchable app on the phone, for the "apps without filtering" page. */
class InstalledApp(val pkg: String, val label: String, val icon: ImageBitmap?)

/**
 * "Apps without filtering" (spec 3.2.4.1): every launchable app with a switch, on = not filtered. Unfiltered apps are
 * listed first; the split is taken when the list loads (and on reset), so a row does not jump away under the finger
 * when its switch flips. Banks, HMOs and government apps are always unfiltered and are not listed (spec 3.2.4).
 */
@Composable
internal fun ExcludedAppsPage(state: HomeUiState, actions: HomeActions, onBack: () -> Unit) {
    var apps by remember { mutableStateOf<List<InstalledApp>?>(null) }
    LaunchedEffect(Unit) { apps = actions.loadApps() }
    var query by rememberSaveable { mutableStateOf("") }
    // Which apps open in the top group: the list as it was when the page loaded or was reset.
    var resetCount by remember { mutableStateOf(0) }
    val topGroup = remember(apps, resetCount) { state.excludedApps }

    val all = apps
    val shown = all?.filter { query.isBlank() || it.label.contains(query.trim(), ignoreCase = true) }
    val (top, rest) = shown?.partition { it.pkg in topGroup } ?: (emptyList<InstalledApp>() to emptyList())

    LazyColumn(
        Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding().imePadding(),
        contentPadding = PaddingValues(start = NiDimens.ScreenPadding, end = NiDimens.ScreenPadding, top = 12.dp, bottom = 40.dp),
    ) {
        item {
            NiPageHeader(stringResource(R.string.excluded_title), onBack)
            Spacer(Modifier.height(20.dp))
            Text(stringResource(R.string.excluded_intro).noOrphan(), style = NiType.Supporting)
            Spacer(Modifier.height(20.dp))
            SearchField(query) { query = it }
        }
        if (all == null) {
            item { Text(stringResource(R.string.excluded_loading), style = NiType.Caption, modifier = Modifier.padding(top = 24.dp)) }
        } else {
            if (top.isNotEmpty()) {
                item { GroupTitle(stringResource(R.string.excluded_group_off, top.size)) }
                items(top, key = { "t:" + it.pkg }) { AppRow(it, it.pkg in state.excludedApps, actions.onAppExcluded) }
            }
            if (rest.isNotEmpty()) {
                item { GroupTitle(stringResource(R.string.excluded_group_on)) }
                items(rest, key = { "r:" + it.pkg }) { AppRow(it, it.pkg in state.excludedApps, actions.onAppExcluded) }
            }
            if (shown.isNullOrEmpty()) {
                item { Text(stringResource(R.string.excluded_no_match), style = NiType.Caption, modifier = Modifier.padding(top = 24.dp)) }
            }
            if (state.excludedEdited) {
                item {
                    Box(Modifier.fillMaxWidth().padding(top = 24.dp), contentAlignment = Alignment.Center) {
                        NiTextButton(stringResource(R.string.excluded_reset), {
                            actions.onExcludedReset()
                            resetCount++
                        })
                    }
                }
            }
        }
    }
}

@Composable
private fun GroupTitle(text: String) {
    Column {
        Spacer(Modifier.height(28.dp))
        NiSectionTitle(text)
        Spacer(Modifier.height(4.dp))
    }
}

@Composable
private fun SearchField(value: String, onChange: (String) -> Unit) {
    val shape = RoundedCornerShape(NiDimens.ContainerRadius)
    BasicTextField(
        value = value,
        onValueChange = onChange,
        singleLine = true,
        textStyle = NiType.Body.copy(color = NiColors.TextPrimary),
        cursorBrush = SolidColor(NiColors.TecheletLight),
        keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
        modifier = Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(NiColors.BgSurface)
            .border(1.dp, NiColors.BorderSubtle, shape)
            .padding(horizontal = 16.dp, vertical = 14.dp),
        decorationBox = { inner ->
            Box {
                if (value.isEmpty()) Text(stringResource(R.string.excluded_search), style = NiType.Body.copy(color = NiColors.TextTertiary))
                inner()
            }
        },
    )
}

@Composable
private fun AppRow(app: InstalledApp, excluded: Boolean, onChange: (String, Boolean) -> Unit) {
    Column {
        Row(
            Modifier
                .fillMaxWidth()
                .tactileClick(
                    role = Role.Switch,
                    haptic = if (excluded) HapticFeedbackType.ToggleOff else HapticFeedbackType.ToggleOn,
                ) { onChange(app.pkg, !excluded) }
                .semantics(mergeDescendants = true) {
                    toggleableState = if (excluded) ToggleableState.On else ToggleableState.Off
                }
                .padding(vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Start,
        ) {
            val icon = app.icon
            if (icon != null) {
                Image(icon, contentDescription = null, modifier = Modifier.size(40.dp))
            } else {
                Box(Modifier.size(40.dp).clip(RoundedCornerShape(12.dp)).background(NiColors.BgSurfaceMuted))
            }
            Spacer(Modifier.width(16.dp))
            Text(app.label, style = NiType.BodyStrong, modifier = Modifier.weight(1f))
            Spacer(Modifier.width(12.dp))
            NiToggle(excluded)
        }
        NiDivider(startIndent = 56.dp)
    }
}
