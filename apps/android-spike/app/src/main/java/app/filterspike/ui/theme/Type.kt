package app.filterspike.ui.theme

import android.content.Context
import android.graphics.Typeface
import androidx.annotation.FontRes
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.AndroidFont
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontLoadingStrategy
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontVariation
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.LineBreak
import androidx.compose.ui.unit.sp
import app.filterspike.R
import android.graphics.fonts.Font as PlatformFont
import android.graphics.fonts.FontFamily as PlatformFontFamily
import android.graphics.fonts.FontStyle as PlatformFontStyle

/**
 * Font families (docs/design/design-system.md section 3), bundled in res/font (SIL OFL 1.1; licenses in
 * docs/design/fonts/). IBM Plex Sans Hebrew covers Hebrew and Latin; Inter is for numbers only;
 * Alephbeis Sans is for the big titles only (Display, Headline, Ambient).
 */
object NiFonts {
    /**
     * Alephbeis Sans has Hebrew and digits but no Latin letters at all, so each weight carries the
     * matching Plex weight as its fallback: Latin inside a title (or an English translation) is drawn
     * in Plex, never in the system's Roboto.
     */
    val Title = FontFamily(
        FallbackFont(R.font.alephbeis_sans_light, R.font.ibm_plex_sans_hebrew_light, FontWeight.Light),
        FallbackFont(R.font.alephbeis_sans_regular, R.font.ibm_plex_sans_hebrew_regular, FontWeight.Normal),
        FallbackFont(R.font.alephbeis_sans_medium, R.font.ibm_plex_sans_hebrew_medium, FontWeight.Medium),
        FallbackFont(R.font.alephbeis_sans_semibold, R.font.ibm_plex_sans_hebrew_semibold, FontWeight.SemiBold),
    )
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

/**
 * One weight of a font family whose missing glyphs come from [fallback] (a second res/font file),
 * then from the system. Compose's own FontFamily picks a font by weight only and has no per-glyph
 * fallback between bundled fonts, so this builds a platform Typeface with a custom fallback chain
 * (API 29+; minSdk is 30).
 */
private class FallbackFont(
    @FontRes val primary: Int,
    @FontRes val fallback: Int,
    override val weight: FontWeight,
) : AndroidFont(FontLoadingStrategy.Blocking, Loader, FontVariation.Settings()) {
    override val style: FontStyle = FontStyle.Normal

    private object Loader : TypefaceLoader {
        override fun loadBlocking(context: Context, font: AndroidFont): Typeface {
            font as FallbackFont
            val w = font.weight.weight
            fun family(@FontRes id: Int) = PlatformFontFamily.Builder(
                PlatformFont.Builder(context.resources, id).setWeight(w).build(),
            ).build()
            return Typeface.CustomFallbackBuilder(family(font.primary))
                .addCustomFallback(family(font.fallback))
                .setSystemFallback("sans-serif")
                .setStyle(PlatformFontStyle(w, PlatformFontStyle.FONT_SLANT_UPRIGHT))
                .build()
        }

        override suspend fun awaitLoad(context: Context, font: AndroidFont): Typeface =
            loadBlocking(context, font)
    }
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
 * Weights stay light (Regular/Medium; Bold is not used; the thin Alephbeis titles take SemiBold, which
 * reads like Plex Medium): hierarchy comes from size, colour and air.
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

    /**
     * The one big statement of a screen (the filter's status, the welcome promise). Alephbeis letters
     * are ~8% shorter than Plex's at the same size, so the title styles are 1-2 sp larger than before,
     * and its strokes are thinner, so titles take one weight step more than Plex would (SemiBold in
     * Alephbeis looks like Plex Medium; user, 11 Dec 2026: Medium read too thin).
     */
    val Display = TextStyle(
        fontFamily = NiFonts.Title, fontWeight = FontWeight.SemiBold,
        fontSize = 36.sp, lineHeight = 44.sp, letterSpacing = (-0.6).sp,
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
        fontFamily = NiFonts.Title, fontWeight = FontWeight.SemiBold,
        fontSize = 28.sp, lineHeight = 36.sp, letterSpacing = (-0.4).sp,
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
        fontFamily = NiFonts.Title, fontWeight = FontWeight.Normal,
        fontSize = 21.sp, lineHeight = 31.sp, letterSpacing = (-0.2).sp,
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
