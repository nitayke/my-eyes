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
- **NO Bold (700) text.** Weights stay at Light/Regular/Medium; hierarchy comes from size, colour and air (added 11 Dec 2026: Bold everywhere read heavy and generic). Big titles use `IBM Plex Sans Hebrew Light (300)` (user, 15 Dec 2026).
- **NO more than one bright white element per screen** (usually the main button). Segmented thumbs, toggle thumbs when off and step badges are dark/grey; white is the selected *label*, not the control.
- **NO wall of cards.** A screen shows at most 2-3 cards; settings and long notes live on inner pages (section 6).
- **NO hard cut-offs** where scrolling text meets pinned buttons: fade it into the black (32dp gradient).
- **NO text below 4.5:1 contrast** on its surface (the old 40%-alpha tertiary grey was ~2.5:1).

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
- `TextTertiary = Color(0xFF8B8A90)` — Captions, row subtitles, level descriptions, inactive icons (solid grey, 5.4:1 on `BgSurface`; was 40%-alpha silver, ~2.5:1, too faint to read)
- `TextMetallicGradient = listOf(Color(0xFFBCBBC0), Color(0xFFFFFFFF))` — Use via `TextStyle(brush = Brush.verticalGradient(TextMetallicGradient))` on hero metrics and display titles.

### NI Techelet-Sapphire Accent Palette (Active Protection & Focus ONLY)
- `TecheletLight = Color(0xFF38BDF8)` — Luminous sky-blue highlight
- `TecheletDeep = Color(0xFF3B82F6)` — Deep sapphire accent
- `TecheletGradient = listOf(Color(0xFF7DD3FC), Color(0xFF3B82F6))` — Active progress rings, sliders, and active card borders
- `TecheletGlow = Color(0xFF38BDF8).copy(alpha = 0.16f)` — Subtle radial glow of the active 3D hero emblem (drawn *over* the image with a screen blend, see 5.A)
- `TecheletSoft = Color(0xFF38BDF8).copy(alpha = 0.16f)` — Fill of the level-ladder nodes the chosen level includes
- `StatusWarning = Color(0xFFFBBF24)` — Warm amber (permission needed / caution)
- `StatusDanger = Color(0xFFF87171)` — Soft coral red (destructive actions only)

---

## 3. Typography & Hebrew RTL Rules

### Font Families (`res/font/`)
1. **Primary Hebrew, Titles & UI:** `IBM Plex Sans Hebrew` (Light 300, Regular 400, Medium 500, SemiBold 600, Bold 700). Unified across titles and body for calm, minimalist harmony (user, 15 Dec 2026; replaced `Alephbeis Sans`).
2. **Metrics, Timers & Large Numbers:** `Inter` (Regular 400, Medium 500, SemiBold 600, Bold 700) with `fontFeatureSettings = "tnum"` (tabular numerals so counters/timers never jitter).

### Type Scale (`ui/theme/Type.kt`, revised 15 Dec 2026: unified IBM Plex Hebrew, Light 300 titles, no Bold)
- **Hero Metric (Inter):** `52.sp`, `Regular (400)`, `lineHeight = 56.sp`, `letterSpacing = (-1.5).sp`, `fontFeatureSettings = "tnum"`, `TextMetallicGradient`. Large and light, floating on the black (no card).
- **Display (IBM Plex Hebrew):** `34.sp`, `Light (300)`, `lineHeight = 42.sp`, `letterSpacing = (-0.6).sp` — the one big statement of a screen (the filter's status, the welcome promise).
  - **Display Metallic:** Display with `TextMetallicGradient` (vertical, like the hero numbers), only on the home screen's one-line "filter active" title (`NiType.DisplayMetallic`, user 11 Dec 2026). Never on a two-line title: the brush spans the whole paragraph, so the second line comes out grey.
- **Headline (IBM Plex Hebrew):** `26.sp`, `Light (300)`, `lineHeight = 34.sp`, `letterSpacing = (-0.4).sp` — page titles.
- **Subheading (IBM Plex Hebrew):** `17.sp`, `Medium (500)`, `lineHeight = 24.sp`, `letterSpacing = (-0.2).sp` — card titles.
- **Body (IBM Plex Hebrew):** `15.sp`, `Regular (400)`, `lineHeight = 23.sp`, `color = TextSecondary`.
- **Body Strong (IBM Plex Hebrew):** `15.sp`, `Medium (500)`, `color = TextPrimary` — row and option titles.
- **Supporting Copy (IBM Plex Hebrew):** `14.sp`, `Regular (400)`, `lineHeight = 21.sp`, `color = TextSecondary`.
- **Caption (IBM Plex Hebrew):** `13.sp`, `Regular (400)`, `lineHeight = 19.sp`, `color = TextTertiary` — row subtitles, level descriptions, small notes.
- **Ambient / Calm Display (IBM Plex Hebrew):** `20.sp`, `Light (300)`, `lineHeight = 30.sp`, `color = TextAmbient` — one or two calm lines only (onboarding), never a long paragraph.
- **Overline (IBM Plex Hebrew):** `13.sp`, `Medium (500)`, `letterSpacing = 0.3.sp`, `color = TextTertiary` — the quiet caption above a group of cards (replaces bold section headings).
- **Label / Pill (IBM Plex Hebrew):** `12.sp`, `Medium (500)`, `lineHeight = 16.sp`, `letterSpacing = 0.2.sp`.
- **Button:** `16.sp`, `Medium (500)`.

### Line breaking
- Titles use `lineBreak = LineBreak.Heading` (balanced lines), paragraphs `LineBreak.Paragraph` (no lone last word). Both are in the styles, so no screen has to remember them (Android 13+; older phones fall back to simple breaking).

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
- Center a `220.dp`–`240.dp` `Box` on `BgPureBlack`; on phones lower than 720dp the box is `168.dp` high (the image is cropped: only black above and below the eye goes).
- **The lens images are opaque (RGB on pure black).** A glow drawn *behind* them (`drawBehind`) is hidden completely by the image's black pixels (this was the case until 11 Dec 2026). Draw it *after* the content (`drawWithContent`) with `BlendMode.Screen`: an oval (`scale(1.2f, 0.78f)`, like the eye) radial gradient of `TecheletLight` at 14% (centre) / 20% (middle) / transparent (edge).
- Transition between states with `Crossfade(targetState = isProtected, animationSpec = tween(500))`.
- When `isProtected == true`, apply a very slow, calm breath (`3500ms`, `RepeatMode.Reverse`) via `rememberInfiniteTransition()`: the lens scales `1.0f` to `1.03f` and the glow brightens from 70% to 100% with it.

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
- Pass `indication = null` to `.clickable(...)` so the grey Android ripple never shows.
- **Haptic vocabulary** (Compose 1.8 `HapticFeedbackType`, pass `haptic =`): `ToggleOn` / `ToggleOff` for switches, `SegmentTick` for segmented options and ladder steps (a detent), `Confirm` for the screen's main action (`strongHaptic`), `TextHandleMove` (a light tick) for everything else.

### E. Floating Pill Navigation Bar
- Centered `Row` (`height = 62.dp`, `CircleShape`), floating `16.dp` above `navigationBarsPadding()`.
- Background: `BgGlassFloating`, `border(1.dp, BorderHighlight, CircleShape)`.
- Active tab: crisp `TextPrimary` icon inside a subtle `Color.White.copy(alpha = 0.10f)` pill; inactive tabs: `TextTertiary`.

### F. Motion & Transitions
- **Default Spring:** `spring(dampingRatio = 0.78f, stiffness = Spring.StiffnessMediumLow)`
- **Page Spring:** `spring(dampingRatio = 1f, stiffness = Spring.StiffnessLow)` for page changes and entrances (nothing bounces).
- **State Changes:** Use `AnimatedContent` with `fadeIn() + scaleIn(initialScale = 0.97f)` paired with `fadeOut()`.
- **Entrance:** the main page's blocks rise in once per open (`Modifier.riseIn(index, play)`: fade + 20dp rise, 55ms apart). Not after rotation, not when coming back from an inner page, not with the phone's animations off.
- **Inner pages** slide a quarter width in from the end side (the left in Hebrew) with a fade; system back returns.
- **Between activities:** cross-fade (`android.R.anim.fade_in/fade_out`), never the system slide.
- **Count-Up Numbers:** Animate numeric stats smoothly when loaded or updated instead of snapping abruptly.

### G. Controls (as built)
- **Toggle:** muted track + grey (`TextTertiary`) thumb when off; techelet gradient track + white thumb when on, with the gradient's dark end under the thumb in both directions of writing.
- **Segmented:** dark track; the chosen segment is a raised `BgSurfaceMuted` pill with a `BorderHighlight` hairline and a white label; the others are `TextTertiary`.
- **Level ladder (`NiLevelLadder`):** one row per level joined by a 2dp rail. Levels add up, so every step up to the chosen one is lit: the chosen node is a full `TecheletLight` disc (black number), the levels it includes are `TecheletSoft` discs with a `BorderActive` ring, stricter levels an outline only; the rail between lit nodes is techelet. Each row is a radio button with a `SegmentTick`.
- **Rows inside a card** (`NiToggleRow`, `NiNavRow`): 40dp icon chip, Body Strong title, Caption subtitle; dividers are indented 56dp so they start under the text. A row that opens a page ends in a `TextTertiary` chevron (auto-mirrored).
- **Folded notice** (battery): one line with an amber dot and a down chevron; a tap unfolds the text and its button.
- **Large text:** heights are minimums (`heightIn`), never fixed, and the text scrolls while the buttons stay on the screen (`NiBottomBar`, dialogs). Only the two big numbers and the segment labels stop growing.
- **Lists inside a text** (the disclosure's "•" lines) render as rows with a 5dp dot; the words stay exactly the string's.

## 6. Home Information Architecture (11 Dec 2026)
The home screen is three pages in one activity (system back returns to the main page):
- **Main:** status pill + name, the lens, the status (Display) with a level chip, the setup steps until the filter worked once, today's two numbers (checked, covered) with the last check under them, the one-time question about the level, the folded battery note (only while the service is on), the collector card, and one card with three rows: "filter settings", "privacy and info" and "write to us". The main button is pinned under the page (`NiBottomBar`); there is none while the filter works.
- **Settings:** the level ladder, the options, the scroll cover, and "turn off in accessibility settings" as a quiet text button at the bottom (always one tap away, spec 1.2.3).
- **Info:** the privacy promise (the techelet-bordered card), beta, then withdraw consent, licenses, the spike panel and the version.

---

## 7. Mandatory Self-Review Checklist Before Outputting Code
Before finalizing any Composable screen, verify:
1. Is the screen background pure `#000000` (not grey, not colorful gradient)?
2. Are Techelet-Sapphire accents restricted ONLY to active protection states, sliders/the level ladder, and subtle borders?
3. Are titles `Medium` (`#FFFFFF`, no Bold anywhere) and body texts `Regular` (`#BCBBC0`) in `IBM Plex Sans Hebrew`, with every text at >= 4.5:1?
4. Do all large numbers/counters use `Inter` with `fontFeatureSettings = "tnum"`?
5. Do all clickable elements use `tactileClick` (scale + the right haptic, zero grey Material ripple)?
6. Is there generous black breathing room between sections and full RTL alignment?
7. Is there only one bright white element, and at most 2-3 cards, on the screen?
8. Check it on a device or emulator screenshot, not only in code: lone last words, hidden glows and faint text only show there.