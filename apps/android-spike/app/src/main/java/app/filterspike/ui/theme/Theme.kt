package app.filterspike.ui.theme

import android.text.TextUtils
import android.view.View
import java.util.Locale
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.background
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.LocalRippleConfiguration
import androidx.compose.material3.LocalTextStyle
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.res.stringResource
import app.filterspike.R
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp

/** Spacing on the 8dp grid, radii and motion (design system section 4 / plan section 6). */
object NiDimens {
    val ScreenPadding = 24.dp
    val CardPadding = 20.dp
    val SectionGap = 24.dp
    /** Space between a group's overline caption and its card. */
    val CaptionGap = 12.dp
    val CardRadius = 24.dp
    val ContainerRadius = 16.dp
    val ButtonHeight = 54.dp
}

object NiMotion {
    fun <T> default() = spring<T>(dampingRatio = 0.78f, stiffness = Spring.StiffnessMediumLow)
    fun <T> press() = spring<T>(dampingRatio = 0.7f, stiffness = Spring.StiffnessMedium)
    /** Page changes and entrances: a little slower and fully damped, so nothing bounces. */
    fun <T> page() = spring<T>(dampingRatio = 1f, stiffness = Spring.StiffnessLow)
    /** Delay between the blocks of a screen as they rise in. */
    const val STAGGER_MS = 55L
}

// Material 3 is only a fallback for the odd stock widget: every slot maps to our tokens.
private val NiColorScheme = darkColorScheme(
    primary = NiColors.TextPrimary,
    onPrimary = NiColors.BgPureBlack,
    secondary = NiColors.TecheletLight,
    onSecondary = NiColors.BgPureBlack,
    background = NiColors.BgPureBlack,
    onBackground = NiColors.TextPrimary,
    surface = NiColors.BgSurface,
    onSurface = NiColors.TextPrimary,
    surfaceVariant = NiColors.BgSurfaceElevated,
    onSurfaceVariant = NiColors.TextSecondary,
    surfaceContainer = NiColors.BgSurface,
    surfaceContainerHigh = NiColors.BgSurfaceElevated,
    surfaceContainerHighest = NiColors.BgSurfaceMuted,
    outline = NiColors.BorderHighlight,
    outlineVariant = NiColors.BorderSubtle,
    error = NiColors.StatusDanger,
)

private val NiMaterialTypography = Typography(
    headlineLarge = NiType.Display,
    headlineMedium = NiType.Headline,
    titleMedium = NiType.Subheading,
    bodyLarge = NiType.Body,
    bodyMedium = NiType.Supporting,
    labelMedium = NiType.Label,
    labelLarge = NiType.Button,
)

/**
 * Root of every Compose screen: Hebrew RTL, pure black canvas, no Material ripple
 * (clickables use Modifier.tactileClick instead).
 */
@OptIn(ExperimentalMaterial3Api::class)   // LocalRippleConfiguration
@Composable
fun NiTheme(content: @Composable () -> Unit) {
    // The direction follows the language the strings are in (`ui_language`, like Ui.applyLanguageDirection),
    // not the phone's locale: Hebrew stays RTL on an English phone, and a later values-en stays LTR.
    val lang = stringResource(R.string.ui_language)
    val direction = if (TextUtils.getLayoutDirectionFromLocale(Locale.forLanguageTag(lang)) ==
        View.LAYOUT_DIRECTION_RTL) LayoutDirection.Rtl else LayoutDirection.Ltr
    MaterialTheme(colorScheme = NiColorScheme, typography = NiMaterialTypography) {
        CompositionLocalProvider(
            LocalLayoutDirection provides direction,
            LocalRippleConfiguration provides null,
            LocalTextStyle provides NiType.Body,
        ) {
            Box(Modifier.fillMaxSize().background(NiColors.BgPureBlack)) { content() }
        }
    }
}
