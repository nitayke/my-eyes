# DESIGN_SYSTEM.md — NI ("עיניי") Premium Dark UI (Jetpack Compose / Hebrew RTL)

You are building **NI ("עיניי")**, a high-craft Android privacy & eye-protection app in **Jetpack Compose (Kotlin)** with a **Hebrew (RTL)** interface.
The aesthetic is **pure OLED monochrome luxury**: calm, spatial, tactile, discreet, and razor-sharp, accented strictly with a refined **Techelet-Sapphire** glow when protection is active.
**CRITICAL GOAL:** The UI must NEVER look like default Material 3 or "AI-generated Android UI".

---

## 1. Strict Negative Rules (NEVER DO THESE)
- **NO default Material 3 `Card`, `TopAppBar`, `NavigationBar`, or `FloatingActionButton` styling.** Build custom surfaces using `Box` / `Surface` with explicit backgrounds, rounded corners, and hairline borders.
- **NO colorful full-screen backgrounds or gradients.** The screen canvas is ALWAYS pure OLED black (`#000000`). Techelet-Sapphire accents are strictly reserved for active protection states, progress indicators, sliders, and subtle borders.
- **NO heavy drop shadows (`shadowElevation`).** Hierarchy is created through tonal dark surfaces, `1.dp` hairline borders, and typography contrast.
- **NO default Android grey ripple** on primary buttons or cards. Use a custom **scale-down press animation (`0.96f`) + haptic feedback**.
- **NO cramped layouts.** Generous black negative space is a core design element that makes the app feel calm and premium.
- **NO default `Roboto` font.**
- **NO linear `tween()` animations** for interactive transitions. Use spring physics.

---

## 2. Color Tokens — NI ("עיניי") Monochrome & Techelet System

Define these in `ui/theme/Color.kt` and use ONLY these tokens:

### Core Monochrome Palette
- `BgPureBlack = Color(0xFF000000)` — Main screen canvas (true OLED black)
- `BgSurface = Color(0xFF141416)` — Standard card / container background
- `BgSurfaceElevated = Color(0xFF1E1F24)` — Elevated sheets, active toggles, secondary pills
- `BgSurfaceMuted = Color(0xFF2E3036)` — Subtle pill badges, inactive tracks, tertiary surfaces
- `BgGlassFloating = Color(0xD9121316)` — Floating navigation pill (85% alpha)

### Borders & Dividers (Hairline Precision)
- `BorderSubtle = Color.White.copy(alpha = 0.09f)` — Default `1.dp` card border
- `BorderHighlight = Color.White.copy(alpha = 0.18f)` — Focused / floating nav border
- `BorderActive = Color(0xFF38BDF8).copy(alpha = 0.35f)` — Active protection card border
- `DividerSubtle = Color.White.copy(alpha = 0.07f)` — `0.5.dp` or `1.dp` horizontal dividers

### Text Hierarchy
- `TextPrimary = Color(0xFFFFFFFF)` — Headlines, primary CTAs, active values
- `TextSecondary = Color(0xFFBCBBC0)` — Body copy, subtitles, descriptions (silver-grey)
- `TextAmbient = Color(0xB3FFFFFF)` — Calm ambient prompts (70% white, paired with Light weight)
- `TextTertiary = Color(0x66BCBBC0)` — Captions, timestamps, inactive icons (40% alpha)
- `TextMetallicGradient = listOf(Color(0xFFBCBBC0), Color(0xFFFFFFFF))` — Use via `TextStyle(brush = Brush.verticalGradient(TextMetallicGradient))` on hero metrics and display titles.

### NI Techelet-Sapphire Accent Palette (Active Protection & Focus ONLY)
- `TecheletLight = Color(0xFF38BDF8)` — Luminous sky-blue highlight
- `TecheletDeep = Color(0xFF3B82F6)` — Deep sapphire accent
- `TecheletGradient = listOf(Color(0xFF7DD3FC), Color(0xFF3B82F6))` — Active progress rings, sliders, and active card borders
- `TecheletGlow = Color(0xFF38BDF8).copy(alpha = 0.16f)` — Subtle `Brush.radialGradient` behind the active 3D hero emblem
- `StatusWarning = Color(0xFFFBBF24)` — Warm amber (permission needed / caution)
- `StatusDanger = Color(0xFFF87171)` — Soft coral red (destructive actions only)

---

## 3. Typography & Hebrew RTL Rules

### Font Families (`res/font/`)
1. **Primary Hebrew & UI:** `IBM Plex Sans Hebrew` (Light 300, Regular 400, Medium 500, SemiBold 600, Bold 700).
2. **Metrics, Timers & Large Numbers:** `Inter` (Light 300, Regular 400, Medium 500, SemiBold 600, Bold 700) with `fontFeatureSettings = "tnum"` (tabular numerals so counters/timers never jitter).

### Type Scale (`ui/theme/Type.kt`)
- **Hero Metric (Inter):** `48.sp`, `Bold (700)`, `lineHeight = 52.sp`, `letterSpacing = (-1.5).sp`, `fontFeatureSettings = "tnum"`, optional `TextMetallicGradient`.
- **Headline (IBM Plex Hebrew):** `28.sp`, `Bold (700)`, `lineHeight = 34.sp`, `letterSpacing = (-0.8).sp`, `color = TextPrimary`.
- **Subheading (IBM Plex Hebrew):** `18.sp`, `SemiBold (600)`, `lineHeight = 24.sp`, `letterSpacing = (-0.3).sp`, `color = TextPrimary`.
- **Body (IBM Plex Hebrew):** `15.sp`, `Medium (500)`, `lineHeight = 22.sp`, `color = TextSecondary`.
- **Secondary / Supporting Copy (IBM Plex Hebrew):** `14.sp`, `Regular (400)`, `lineHeight = 20.sp`, `color = TextSecondary`.
- **Ambient / Calm Display (IBM Plex Hebrew):** `20.sp`, `Light (300)`, `lineHeight = 28.sp`, `letterSpacing = (-0.3).sp`, `color = TextAmbient` (use for calm status, onboarding, or pause messages).
- **Label / Pill (IBM Plex Hebrew):** `12.sp`, `Medium (500)`, `lineHeight = 16.sp`, `letterSpacing = 0.2.sp`.

### Hebrew RTL Enforcement
- Wrap root theme in `CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl)`.
- Always use `start` / `end` padding — NEVER `left` / `right`.
- Use `Icons.AutoMirrored.Rounded.*` for directional icons.
- Keep formatted counters, timers (`01:45:00`), and percentages (`82%`) cleanly aligned with `Inter` + `tnum`.

---

## 4. Spacing, Radius & Layout Grid
- **Base Grid:** Strict `8.dp` grid (`4.dp`, `8.dp`, `12.dp`, `16.dp`, `20.dp`, `24.dp`, `32.dp`).
- **Screen Horizontal Padding:** `20.dp`–`24.dp`.
- **Card Internal Padding:** `20.dp`.
- **Vertical Gap Between Sections:** `20.dp`–`28.dp` (generous breathing room).
- **Corner Radii:**
  - Cards / Bottom Sheets: `24.dp`–`28.dp`
  - Secondary Containers / Inputs: `16.dp`
  - Primary Buttons / Pills / Floating Nav: `CircleShape` (full pill)

---

## 5. Signature Component Recipes

### A. Home Screen 3D Hero Emblem (`NiHeroEmblem`)
- Uses two matching 1:1 drawables on pure black: `R.drawable.hero_lens_active` (sapphire glow) and `R.drawable.hero_lens_paused` (monochrome charcoal/silver).
- Center a `220.dp`–`240.dp` `Box` on `BgPureBlack`.
- Behind the image, when `isProtected == true`, draw a soft `Brush.radialGradient(listOf(TecheletGlow, Color.Transparent))` using `drawBehind`.
- Transition between states with `Crossfade(targetState = isProtected, animationSpec = tween(500))`.
- When `isProtected == true`, apply a very slow, calm breathing scale animation (`1.0f` to `1.03f` over `3500ms`, `RepeatMode.Reverse`) via `rememberInfiniteTransition()`.

### B. NI Surface Card (`NiCard`)
- `Box` / `Column` with `clip(RoundedCornerShape(24.dp))`
- `background(BgSurface)`
- `border(1.dp, BorderSubtle, RoundedCornerShape(24.dp))`
- When representing an **active protection state**, replace the border with a `1.dp` gradient border using `Brush.linearGradient(TecheletGradient)` at `0.40f` alpha — keep the card interior dark (`BgSurface`).

### C. Primary CTA Button (High-Contrast Monochrome)
- Full-width pill (`CircleShape`), height `54.dp`.
- Primary CTA: `TextPrimary` (`#FFFFFF`) background with `BgPureBlack` (`#000000`) `SemiBold` text.
- Secondary CTA: `BgSurfaceElevated` (`#1E1F24`) with `1.dp` `BorderSubtle` and `TextPrimary` text.
- Uses `tactileClick`.

### D. Tactile Pressable Modifier (`Modifier.tactileClick`)
Every button and clickable card MUST use this custom modifier instead of Material ripple:
- Track `MutableInteractionSource` + `collectIsPressedAsState()`.
- Animate scale: `animateFloatAsState(if (isPressed) 0.96f else 1f, spring(dampingRatio = 0.7f, stiffness = Spring.StiffnessMedium))`.
- Trigger `LocalHapticFeedback.current.performHapticFeedback(HapticFeedbackType.TextHandleMove)` (or `LongPress` for major toggle actions) on click.
- Pass `indication = null` to `.clickable(...)` so the grey Android ripple never shows.

### E. Floating Pill Navigation Bar
- Centered `Row` (`height = 62.dp`, `CircleShape`), floating `16.dp` above `navigationBarsPadding()`.
- Background: `BgGlassFloating`, `border(1.dp, BorderHighlight, CircleShape)`.
- Active tab: crisp `TextPrimary` icon inside a subtle `Color.White.copy(alpha = 0.10f)` pill; inactive tabs: `TextTertiary`.

### F. Motion & Transitions
- **Default Spring:** `spring(dampingRatio = 0.78f, stiffness = Spring.StiffnessMediumLow)`
- **State Changes:** Use `AnimatedContent` with `fadeIn() + scaleIn(initialScale = 0.97f)` paired with `fadeOut()`.
- **Count-Up Numbers:** Animate numeric stats smoothly when loaded or updated instead of snapping abruptly.

---

## 6. Mandatory Self-Review Checklist Before Outputting Code
Before finalizing any Composable screen, verify:
1. Is the screen background pure `#000000` (not grey, not colorful gradient)?
2. Are Techelet-Sapphire accents restricted ONLY to active protection states, sliders, and subtle borders?
3. Are headlines tight-tracked `Bold` (`#FFFFFF`) and body texts `Medium/Regular` (`#BCBBC0`) in `IBM Plex Sans Hebrew`?
4. Do all large numbers/counters use `Inter` with `fontFeatureSettings = "tnum"`?
5. Do all clickable elements use `tactileClick` (scale + haptics, zero grey Material ripple)?
6. Is there generous black breathing room between sections and full RTL alignment?