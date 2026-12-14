# NI ("עיניי") — UI Design System & Jetpack Compose Refactor Specification

## 0. Mission & Scope
You are refactoring the UI layer of **`apps/android-spike`** — an Android eye-protection and real-time image-blurring app named **NI ("עיניי")** — from traditional Android XML Views (~1,500 lines across `Home`, `Welcome`, `Disclosure`, and `OrbView`) to **Jetpack Compose (Kotlin)** with a **Hebrew (RTL)** interface.

The target visual quality is **ultra-high-craft, pure OLED monochrome luxury** (inspired by the craft level of top iOS focus apps like Opal, Linear, and Arc, with an original **Techelet-Sapphire** identity).
**CRITICAL GOAL:** The resulting app must feel bespoke, calm, tactile, and discreet. It must NEVER look like default Material 3 or "AI-generated Android UI".

---

## 1. Strict Architectural Boundaries (DO NOT TOUCH)
Before writing any code, respect these hard boundaries:
1. **KEEP the Blur Overlay as a native View/Canvas:** Do NOT convert the `WindowManager` overlay inside `AccessibilityService` to Jetpack Compose. The overlay must remain lightweight with zero Compose runtime overhead.
2. **DO NOT modify core logic:** Do not alter the `AccessibilityService` logic, image detection/ML inference pipeline, screen capture, or permission-checking business logic. Only wire existing state/callbacks into the new Compose screens.
3. **Incremental Migration:** Do NOT rewrite all screens in one giant pass. Follow the **4-Phase Execution Plan** in Section 9 strictly, verifying compilation after each phase.

---

## 2. Strict Negative UI Rules (NEVER DO THESE)
- **NO default Material 3 `Card`, `TopAppBar`, `NavigationBar`, `Switch`, or `FloatingActionButton` styling.** Build custom surfaces using `Box` / `Surface` with explicit backgrounds, `RoundedCornerShape`, and `1.dp` hairline borders.
- **NO colorful full-screen backgrounds or gradients.** The screen canvas is ALWAYS pure OLED black (`#000000`). Techelet-Sapphire accents are strictly reserved for active protection states, progress rings, sliders, and subtle active borders.
- **NO heavy drop shadows (`shadowElevation`).** Hierarchy is created strictly through tonal dark surfaces, `1.dp` translucent borders, and typography contrast.
- **NO default Android grey ripple** on primary buttons or clickable cards. Always use `Modifier.tactileClick` (scale-down animation + haptic feedback + `indication = null`).
- **NO cramped layouts.** Generous black negative space is a core design element.
- **NO default `Roboto` font.** Every single `Text` must inherit from `NiTypography`.
- **NO linear `tween()` animations** for interactive press/state transitions. Use spring physics (`spring(...)`).

---

## 3. Required Assets & Fonts Checklist
Verify these files exist before building UI components. If any are missing, pause and list the exact missing filenames for the user:

### Drawables (`app/src/main/res/drawable/`)
- `hero_lens_active.png` — 3D sculptural frosted glass & dark metal eye with glowing sapphire core on pure `#000000` background.
- `hero_lens_paused.png` — Exact same 3D geometry in muted monochrome charcoal/silver on pure `#000000` background.

### Fonts (`app/src/main/res/font/`)
All filenames must be lowercase with underscores:
- **IBM Plex Sans Hebrew:**
  - `ibm_plex_sans_hebrew_light.ttf` (300)
  - `ibm_plex_sans_hebrew_regular.ttf` (400)
  - `ibm_plex_sans_hebrew_medium.ttf` (500)
  - `ibm_plex_sans_hebrew_semibold.ttf` (600)
  - `ibm_plex_sans_hebrew_bold.ttf` (700)
- **Inter (for numbers, timers, and metrics):**
  - `inter_regular.ttf` (400)
  - `inter_medium.ttf` (500)
  - `inter_semibold.ttf` (600)
  - `inter_bold.ttf` (700)

---

## 4. Color Tokens (`ui/theme/Color.kt`)
Use ONLY these tokens across the entire Compose UI. Never hardcode arbitrary hex colors inside Composables.

```kotlin
package com.yourpackage.ui.theme // Adjust to match project package

import androidx.compose.ui.graphics.Color

object NiColors {
    // Core Monochrome Palette (True OLED)
    val BgPureBlack = Color(0xFF000000)         // Main screen canvas
    val BgSurface = Color(0xFF141416)           // Standard card / container
    val BgSurfaceElevated = Color(0xFF1E1F24)   // Elevated sheets, secondary pills, active rows
    val BgSurfaceMuted = Color(0xFF2E3036)      // Subtle badges, inactive tracks
    val BgGlassFloating = Color(0xD9121316)     // Floating navigation pill (85% alpha)

    // Borders & Dividers (Hairline Precision)
    val BorderSubtle = Color.White.copy(alpha = 0.09f)       // Default 1.dp card border
    val BorderHighlight = Color.White.copy(alpha = 0.18f)    // Floating nav / focused border
    val BorderActive = Color(0xFF38BDF8).copy(alpha = 0.35f) // Active protection border
    val DividerSubtle = Color.White.copy(alpha = 0.07f)      // 0.5.dp / 1.dp dividers

    // Text Hierarchy
    val TextPrimary = Color(0xFFFFFFFF)         // Headlines, primary CTAs, active values
    val TextSecondary = Color(0xFFBCBBC0)       // Body copy, subtitles, descriptions
    val TextAmbient = Color(0xB3FFFFFF)         // Calm ambient prompts (70% white + Light)
    val TextTertiary = Color(0x66BCBBC0)        // Captions, timestamps, inactive icons

    // Metallic Text Gradient (Hero Metrics & Display Titles)
    val TextMetallicGradient = listOf(Color(0xFFBCBBC0), Color(0xFFFFFFFF))

    // NI Techelet-Sapphire Accent Palette (Active Protection & Focus ONLY)
    val TecheletLight = Color(0xFF38BDF8)
    val TecheletDeep = Color(0xFF3B82F6)
    val TecheletGradient = listOf(Color(0xFF7DD3FC), Color(0xFF3B82F6))
    val TecheletGlow = Color(0xFF38BDF8).copy(alpha = 0.16f)

    // Semantic Status
    val StatusWarning = Color(0xFFFBBF24)       // Permission required / paused alert
    val StatusDanger = Color(0xFFF87171)        // Destructive actions only
}
```

---

## 5. Typography & Hebrew RTL System (`ui/theme/Type.kt` & `Theme.kt`)

### Type Scale
- **Hero Metric (`Inter`):** `48.sp`, `Bold (700)`, `lineHeight = 52.sp`, `letterSpacing = (-1.5).sp`, `fontFeatureSettings = "tnum"`, optional `Brush.verticalGradient(NiColors.TextMetallicGradient)`.
- **Headline (`IBM Plex Sans Hebrew`):** `28.sp`, `Bold (700)`, `lineHeight = 34.sp`, `letterSpacing = (-0.8).sp`, `color = NiColors.TextPrimary`.
- **Subheading (`IBM Plex Sans Hebrew`):** `18.sp`, `SemiBold (600)`, `lineHeight = 24.sp`, `letterSpacing = (-0.3).sp`, `color = NiColors.TextPrimary`.
- **Body (`IBM Plex Sans Hebrew`):** `15.sp`, `Medium (500)`, `lineHeight = 22.sp`, `color = NiColors.TextSecondary`.
- **Supporting Copy (`IBM Plex Sans Hebrew`):** `14.sp`, `Regular (400)`, `lineHeight = 20.sp`, `color = NiColors.TextSecondary`.
- **Ambient / Calm Display (`IBM Plex Sans Hebrew`):** `20.sp`, `Light (300)`, `lineHeight = 28.sp`, `letterSpacing = (-0.3).sp`, `color = NiColors.TextAmbient`.
- **Label / Pill (`IBM Plex Sans Hebrew`):** `12.sp`, `Medium (500)`, `lineHeight = 16.sp`, `letterSpacing = 0.2.sp`.

### RTL & Edge-to-Edge Enforcement
- Wrap the root `NiTheme` in:
  `CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl)`
- Enable edge-to-edge in Activities (`enableEdgeToEdge(statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT), navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT))`).
- Always apply `statusBarsPadding()` and `navigationBarsPadding()` cleanly so content never collides with system bars.
- Always use `start` / `end` padding — NEVER `left` / `right`.
- Use `Icons.AutoMirrored.Rounded.*` for directional icons (arrows, chevrons).
- All numbers/counters/timers must use `Inter` with `fontFeatureSettings = "tnum"`.

---

## 6. Spacing, Radius & Motion Standards
- **Grid:** Strict `8.dp` grid (`4.dp`, `8.dp`, `12.dp`, `16.dp`, `20.dp`, `24.dp`, `32.dp`).
- **Screen Horizontal Padding:** `24.dp` (minimum `20.dp`).
- **Card Internal Padding:** `20.dp`.
- **Vertical Gap Between Sections:** `20.dp`–`28.dp`.
- **Corner Radii:**
  - Cards / Bottom Sheets: `24.dp`
  - Secondary Containers / Badges: `16.dp`
  - Primary Buttons / Pills / Floating Nav: `CircleShape`
- **Default Spring:** `spring(dampingRatio = 0.78f, stiffness = Spring.StiffnessMediumLow)`
- **State Swaps:** `AnimatedContent` with `fadeIn() + scaleIn(initialScale = 0.97f)` paired with `fadeOut()`.

---

## 7. Signature Reusable Components (`ui/components/NiComponents.kt`)

Build these exact reusable primitives in Phase 1 and use them everywhere:

### A. `Modifier.tactileClick`
- Uses `remember { MutableInteractionSource() }` and `collectIsPressedAsState()`.
- Animates scale via `animateFloatAsState(targetValue = if (isPressed) 0.96f else 1f, animationSpec = spring(dampingRatio = 0.7f, stiffness = Spring.StiffnessMedium))`.
- Triggers `LocalHapticFeedback.current.performHapticFeedback(HapticFeedbackType.TextHandleMove)` (or `LongPress` when `strongHaptic = true`) on click.
- Passes `indication = null` to `.clickable(...)` so the grey Android ripple never appears.

### B. `NiHeroEmblem(isProtected: Boolean, modifier: Modifier)`
- Replaces the legacy `OrbView.kt`.
- Centered `220.dp`–`240.dp` `Box` on `NiColors.BgPureBlack`.
- When `isProtected == true`:
  - Draws a soft radial ambient glow behind the image using `drawBehind { drawCircle(brush = Brush.radialGradient(listOf(NiColors.TecheletGlow, Color.Transparent))) }`.
  - Applies a slow, calm breathing scale animation (`1.0f` to `1.03f`, `3500ms`, `RepeatMode.Reverse`) via `rememberInfiniteTransition()`.
- Uses `Crossfade(targetState = isProtected, animationSpec = tween(500))` to transition seamlessly between `R.drawable.hero_lens_active` and `R.drawable.hero_lens_paused` with `ContentScale.Fit`.

### C. `NiCard(isActive: Boolean = false, ...)`
- `Column` with `clip(RoundedCornerShape(24.dp))`, `background(NiColors.BgSurface)`, `padding(20.dp)`.
- Border:
  - If `isActive == false`: `border(1.dp, NiColors.BorderSubtle, RoundedCornerShape(24.dp))`
  - If `isActive == true`: `border(1.dp, Brush.linearGradient(NiColors.TecheletGradient.map { it.copy(alpha = 0.45f) }), RoundedCornerShape(24.dp))`

### D. `NiPrimaryButton` & `NiSecondaryButton`
- Full-width `CircleShape` pill, `height = 54.dp`, uses `Modifier.tactileClick`.
- `NiPrimaryButton`: `NiColors.TextPrimary` (`#FFFFFF`) background, `NiColors.BgPureBlack` (`#000000`) `SemiBold` text.
- `NiSecondaryButton`: `NiColors.BgSurfaceElevated` background, `1.dp` `NiColors.BorderSubtle`, `NiColors.TextPrimary` text.

### E. `NiStatusPill`
- Compact `CircleShape` pill (`height = 32.dp`, horizontal padding `14.dp`) showing an animated `8.dp` pulsing dot (`NiColors.TecheletLight` when active, `NiColors.TextTertiary` when paused) + short Hebrew status label.

---

## 8. Screen-by-Screen Design Blueprints

### 1. `HomeScreen` (Replaces Home XML + `OrbView`)
- **Canvas:** Pure `#000000`, generous vertical breathing room.
- **Top Bar:** Minimalist row — small discreet `NI` wordmark or status pill on one side, subtle settings/info icon button (`Icons.Rounded.Tune` / `Settings`) on the other. No heavy `TopAppBar`.
- **Center Hero:** `NiHeroEmblem(isProtected = state.isProtected)` taking visual center stage.
- **Status Block:** Directly below the emblem:
  - Headline: `"מוגן"` (active) or `"מושהה"` (paused) in `Headline` style.
  - Subtitle: Calm supporting line in `TextSecondary` (e.g., `"הסינון פועל מקומית על המכשיר"`).
- **Compact Stats Row (if metrics exist):** Clean `NiCard` displaying today's blurred count using `Inter` (`tnum`) with `TextMetallicGradient`.
- **Bottom Action Area:** Single high-contrast `NiPrimaryButton` to toggle protection (or grant missing permission if `AccessibilityService` is off, with a subtle amber `StatusWarning` indicator).

### 2. `WelcomeScreen` (Onboarding)
- Calm, spacious black canvas.
- Top/Center: `NiHeroEmblem(isProtected = true)` scaled slightly smaller (`160.dp`) or clean hero typography.
- Copy: Clear, respectful Hebrew headline + 2–3 minimal `NiCard` rows highlighting core promises (e.g., 100% on-device privacy, real-time blurring, zero data leaves the phone) with thin rounded icons (`Icons.Rounded.*`).
- Bottom: Pinned `NiPrimaryButton` (`"התחל"` / `"המשך"`).

### 3. `DisclosureScreen` (Prominent Disclosure for `AccessibilityService`)
- **CRITICAL (Google Play Compliance):** Must clearly and transparently explain why `AccessibilityService` is required (to detect and blur immodest images on screen in real time, processed 100% locally on-device with no data collection or transmission).
- Present this in a calm, trustworthy, non-intimidating layout:
  - Clear `Headline` + `Ambient` subtitle.
  - Structured `NiCard` with clean bullet rows explaining what the permission does and does NOT do.
  - Bottom: `NiPrimaryButton` (`"אישור והפעלת הגנה"`) + `NiSecondaryButton` (`"לא עכשיו"`).

---

## 9. Phased Execution Plan (Follow Strictly)

### Phase 1: Foundation & Design System (Zero changes to existing screens)
1. Inspect `apps/android-spike` Gradle files (`build.gradle.kts`, `libs.versions.toml` if present) and add Jetpack Compose dependencies (Compose BOM, `activity-compose`, `material3`, `ui`, `ui-tooling-preview`, `material-icons-extended`) and Compose compiler plugin/options.
2. Verify all required font files and `hero_lens_active.png` / `hero_lens_paused.png` exist in `res/`.
3. Create `ui/theme/Color.kt`, `ui/theme/Type.kt`, `ui/theme/Theme.kt`.
4. Create `ui/components/NiComponents.kt` (`tactileClick`, `NiHeroEmblem`, `NiCard`, `NiPrimaryButton`, `NiSecondaryButton`, `NiStatusPill`).
5. Run `./gradlew :app:assembleDebug` (or the module's build task) to verify clean compilation. **STOP and report before Phase 2.**

### Phase 2: Migrate `Welcome` & `Disclosure`
1. Inspect existing `Welcome` and `Disclosure` Activities/Fragments and preserve all navigation, analytics, and permission callbacks.
2. Implement `WelcomeScreen.kt` and `DisclosureScreen.kt` strictly following Section 8 and `NiTheme`.
3. Replace `setContentView(...)` with `setContent { NiTheme { ... } }` and enable edge-to-edge.
4. Build and verify compilation. **STOP and report before Phase 3.**

### Phase 3: Migrate `Home` (Replace `OrbView`)
1. Inspect existing `Home` Activity/ViewModel/State bindings.
2. Implement `HomeScreen.kt` using `NiHeroEmblem`, `NiCard`, `NiStatusPill`, and `NiPrimaryButton`.
3. Wire all existing state (`isProtected`, accessibility permission state, counters, settings/toggles) cleanly into Compose state (`collectAsStateWithLifecycle` or equivalent).
4. Build and verify compilation. **STOP and report before Phase 4.**

### Phase 4: Cleanup & Final Audit
1. Only after the user confirms all screens run cleanly on device, remove unused legacy XML layouts for `Home`, `Welcome`, `Disclosure`, and delete `OrbView.kt`.
2. Ensure `AccessibilityService` and its native `WindowManager` overlay remain completely untouched and functional.
3. Run a final build and verify against the Self-Review Checklist below.

---

## 10. Mandatory Self-Review Checklist (Run Before Completing Any Phase)
- [ ] Is the background pure `#000000` (no grey canvas, no full-screen color gradients)?
- [ ] Are Techelet-Sapphire accents used ONLY for active protection states, subtle borders, and ambient hero glow?
- [ ] Are all Hebrew strings rendered in `IBM Plex Sans Hebrew` and all numbers/counters in `Inter` with `tnum`?
- [ ] Is full RTL (`LayoutDirection.Rtl`, `start`/`end` padding, `AutoMirrored` icons) enforced?
- [ ] Do all clickable elements use `Modifier.tactileClick` (scale `0.96f` + haptics, zero grey Material ripple)?
- [ ] Are `AccessibilityService` and the native blur overlay completely untouched?