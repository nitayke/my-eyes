package app.filterspike.ui.theme

import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.LineBreak
import androidx.compose.ui.unit.sp
import app.filterspike.R

/**
 * Font families (docs/design/design-system.md section 3), bundled in res/font (SIL OFL 1.1; licenses in
 * docs/design/fonts/). IBM Plex Sans Hebrew covers Hebrew and Latin across all UI and titles; Inter is
 * for numbers only.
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

/**
 * Balanced lines for centred text: Paragraph breaking still leaves a lone last word in short centred
 * paragraphs, Heading (balanced) does not.
 */
fun TextStyle.balanced(): TextStyle = copy(lineBreak = LineBreak.Heading)

/**
 * Joins a paragraph's last two words with a no-break space, so it never ends on one lone short word
 * on its own line (Paragraph breaking does not prevent that). Only for texts of 4+ words.
 */
fun String.noOrphan(): String {
    val end = trimEnd()
    val i = end.lastIndexOf(' ')
    if (i <= 0 || end.count { it == ' ' } < 3 || end.length - i - 1 > 12) return this
    return end.substring(0, i) + ' ' + end.substring(i + 1)
}

/**
 * The type scale. Every Text in the Compose UI takes its style from here.
 * Weights stay light (Light/Regular/Medium; Bold is not used): hierarchy comes from size, colour and
 * air. Big titles (Display, Headline, Ambient) use IBM Plex Sans Hebrew Light (300) for an airy,
 * unified look (user, 15 Dec 2026).
 * Titles balance their lines ([LineBreak.Heading]) and paragraphs avoid a lone last word
 * ([LineBreak.Paragraph]); both take effect on Android 13+.
 */
object NiType {
    /** Counters and metrics: large, regular-weight tabular numerals so they never jitter. */
    val HeroMetric = TextStyle(
        fontFamily = NiFonts.Numbers, fontWeight = FontWeight.Normal,
        fontSize = 52.sp, lineHeight = 56.sp, letterSpacing = (-1.5).sp,
        fontFeatureSettings = TABULAR, color = NiColors.TextPrimary,
    )

    /** HeroMetric painted with the silver-to-white metallic gradient. */
    val HeroMetricMetallic = HeroMetric.copy(
        brush = Brush.verticalGradient(NiColors.TextMetallicGradient),
    )

    /** Small numbers inside rows, badges and pills. */
    val Number = TextStyle(
        fontFamily = NiFonts.Numbers, fontWeight = FontWeight.Medium,
        fontSize = 13.sp, lineHeight = 16.sp, fontFeatureSettings = TABULAR,
        color = NiColors.TextPrimary,
    )

    /** The one big statement of a screen (the filter's status, the welcome promise). */
    val Display = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Light,
        fontSize = 34.sp, lineHeight = 42.sp, letterSpacing = (-0.6).sp,
        color = NiColors.TextPrimary, lineBreak = LineBreak.Heading,
    )

    /**
     * Display painted with the same silver-to-white gradient as the hero numbers. Only for a one-line
     * title (the brush spans the whole paragraph, so a second line would come out grey): the home
     * screen's "filter active" line.
     */
    val DisplayMetallic = Display.copy(
        brush = Brush.verticalGradient(NiColors.TextMetallicGradient),
    )

    /** Page titles. */
    val Headline = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Light,
        fontSize = 26.sp, lineHeight = 34.sp, letterSpacing = (-0.4).sp,
        color = NiColors.TextPrimary, lineBreak = LineBreak.Heading,
    )

    /** Card titles. */
    val Subheading = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Medium,
        fontSize = 17.sp, lineHeight = 24.sp, letterSpacing = (-0.2).sp,
        color = NiColors.TextPrimary, lineBreak = LineBreak.Heading,
    )

    val Body = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Normal,
        fontSize = 15.sp, lineHeight = 23.sp, color = NiColors.TextSecondary,
        lineBreak = LineBreak.Paragraph,
    )

    /** Row and option titles: body size, white, one step heavier. */
    val BodyStrong = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Medium,
        fontSize = 15.sp, lineHeight = 22.sp, color = NiColors.TextPrimary,
        lineBreak = LineBreak.Paragraph,
    )

    val Supporting = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Normal,
        fontSize = 14.sp, lineHeight = 21.sp, color = NiColors.TextSecondary,
        lineBreak = LineBreak.Paragraph,
    )

    /** Second lines under row titles, level descriptions, small notes. */
    val Caption = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Normal,
        fontSize = 13.sp, lineHeight = 19.sp, color = NiColors.TextTertiary,
        lineBreak = LineBreak.Paragraph,
    )

    val Ambient = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Light,
        fontSize = 20.sp, lineHeight = 30.sp, letterSpacing = (-0.2).sp,
        color = NiColors.TextAmbient, lineBreak = LineBreak.Heading,
    )

    /** Quiet caption above a group of cards (replaces bold section headings). */
    val Overline = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Medium,
        fontSize = 13.sp, lineHeight = 18.sp, letterSpacing = 0.3.sp,
        color = NiColors.TextTertiary,
    )

    val Label = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Medium,
        fontSize = 12.sp, lineHeight = 16.sp, letterSpacing = 0.2.sp,
        color = NiColors.TextSecondary,
    )

    /** Text inside the 54dp pill buttons. */
    val Button = TextStyle(
        fontFamily = NiFonts.Hebrew, fontWeight = FontWeight.Medium,
        fontSize = 16.sp, lineHeight = 22.sp,
    )
}
