package app.filterspike.ui.theme

import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import app.filterspike.R

/**
 * Font families (docs/design/design-system.md section 3), bundled in res/font (SIL OFL 1.1; licenses in
 * docs/design/fonts/). IBM Plex Sans Hebrew covers Hebrew and Latin; Inter is for numbers only.
 */
object NiFonts {
    val Hebrew = FontFamily(
        Font(R.font.ibm_plex_sans_hebrew_light, FontWeight.Light),
        Font(R.font.ibm_plex_sans_hebrew_regular, FontWeight.Normal),
        Font(R.font.ibm_plex_sans_hebrew_medium, FontWeight.Medium),
        Font(R.font.ibm_plex_sans_hebrew_semibold, FontWeight.SemiBold),
        Font(R.font.ibm_plex_sans_hebrew_bold, FontWeight.Bold),
    )
    val Numbers = FontFamily(
        Font(R.font.inter_regular, FontWeight.Normal),
        Font(R.font.inter_medium, FontWeight.Medium),
        Font(R.font.inter_semibold, FontWeight.SemiBold),
        Font(R.font.inter_bold, FontWeight.Bold),
    )
}

private const val TABULAR = "tnum"

/** The type scale. Every Text in the Compose UI takes its style from here. */
object NiType {
    /** Counters and metrics: tabular numerals so they never jitter. */
    val HeroMetric = TextStyle(
        fontFamily = NiFonts.Numbers, fontWeight = FontWeight.Bold,
        fontSize = 48.sp, lineHeight = 52.sp, letterSpacing = (-1.5).sp,
        fontFeatureSettings = TABULAR, color = NiColors.TextPrimary,
    )

    /** HeroMetric painted with the silver-to-white metallic gradient. */
    val HeroMetricMetallic = HeroMetric.copy(
        brush = Brush.verticalGradient(NiColors.TextMetallicGradient),
    )

    /** Small numbers inside rows and pills. */
    val Number = TextStyle(
        fontFamily = NiFonts.Numbers, fontWeight = FontWeight.Medium,
        fontSize = 15.sp, lineHeight = 22.sp, fontFeatureSettings = TABULAR,
        color = NiColors.TextPrimary,
    )

    val Headline = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Bold,
        fontSize = 28.sp, lineHeight = 34.sp, letterSpacing = (-0.8).sp,
        color = NiColors.TextPrimary,
    )

    val Subheading = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.SemiBold,
        fontSize = 18.sp, lineHeight = 24.sp, letterSpacing = (-0.3).sp,
        color = NiColors.TextPrimary,
    )

    val Body = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Medium,
        fontSize = 15.sp, lineHeight = 22.sp, color = NiColors.TextSecondary,
    )

    val Supporting = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Normal,
        fontSize = 14.sp, lineHeight = 20.sp, color = NiColors.TextSecondary,
    )

    val Ambient = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Light,
        fontSize = 20.sp, lineHeight = 28.sp, letterSpacing = (-0.3).sp,
        color = NiColors.TextAmbient,
    )

    val Label = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Medium,
        fontSize = 12.sp, lineHeight = 16.sp, letterSpacing = 0.2.sp,
        color = NiColors.TextSecondary,
    )

    /** Text inside the 54dp pill buttons. */
    val Button = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp, lineHeight = 22.sp,
    )
}
