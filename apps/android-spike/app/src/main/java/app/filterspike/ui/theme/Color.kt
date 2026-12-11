package app.filterspike.ui.theme

import androidx.compose.ui.graphics.Color

/** The only colours the Compose UI may use (docs/design/design-system.md section 2). */
object NiColors {
    // Core monochrome palette (true OLED)
    val BgPureBlack = Color(0xFF000000)         // main screen canvas
    val BgSurface = Color(0xFF141416)           // standard card / container
    val BgSurfaceElevated = Color(0xFF1E1F24)   // elevated sheets, secondary pills, active rows
    val BgSurfaceMuted = Color(0xFF2E3036)      // subtle badges, inactive tracks, chosen segment
    val BgGlassFloating = Color(0xD9121316)     // floating navigation pill (85% alpha)

    // Borders and dividers (hairlines)
    val BorderSubtle = Color.White.copy(alpha = 0.09f)
    val BorderHighlight = Color.White.copy(alpha = 0.18f)
    val BorderActive = Color(0xFF38BDF8).copy(alpha = 0.35f)
    val DividerSubtle = Color.White.copy(alpha = 0.07f)

    // Text hierarchy. Every text colour reads at >= 4.5:1 on BgSurface (tertiary: 5.4:1).
    val TextPrimary = Color(0xFFFFFFFF)
    val TextSecondary = Color(0xFFBCBBC0)
    val TextAmbient = Color(0xB3FFFFFF)
    val TextTertiary = Color(0xFF8B8A90)
    val TextMetallicGradient = listOf(Color(0xFFBCBBC0), Color(0xFFFFFFFF))

    // Techelet-sapphire accent: active protection, progress, sliders and active borders only
    val TecheletLight = Color(0xFF38BDF8)
    val TecheletDeep = Color(0xFF3B82F6)
    val TecheletGradient = listOf(Color(0xFF7DD3FC), Color(0xFF3B82F6))
    val TecheletGlow = Color(0xFF38BDF8).copy(alpha = 0.16f)
    /** Lit-but-not-chosen steps of the level ladder (the levels the chosen one includes). */
    val TecheletSoft = Color(0xFF38BDF8).copy(alpha = 0.16f)

    // Semantic status
    val StatusWarning = Color(0xFFFBBF24)       // permission needed / caution
    val StatusDanger = Color(0xFFF87171)        // destructive actions only
}
