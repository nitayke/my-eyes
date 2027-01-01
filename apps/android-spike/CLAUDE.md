# CLAUDE.md: android-spike (the app)

Rules in the root `CLAUDE.md` apply here too (Hebrew replies, one session owns the phone, privacy, i18n).
Paths below are from the repo root unless they start inside `apps/android-spike/`.

One AccessibilityService: motion, then drop rects and maybe show a veil, then debounce, capture,
photo regions, classifier, covers. Every stage is timed into `Metrics`.
File roles, converter setup and install steps: `apps/android-spike/README.md`.

## Pipeline (as of 17 Dec 2026)
- Our classifier (`Modesty.kt`, FP16 weights, dynamic `inputSize` read from TFLite tensor shape, LiteRT `1.4.2`) on every photo region: up to `MAX_CLASSIFY`=12 inferences within
  800 ms; leftovers stay uncovered (user, 16 Dec 2026) until the next scan, which starts at once (`ScanPlan`, 25 Dec 2026); `ScoreCache` reuses scores of photos seen before a short scroll; no
  corner sub-tiles since 6 Dec (they added false covers).
- **Backend & latency findings on Redmi 13 (17 Dec 2026):**
  - **`conv-medium` is ruled out as the primary on-device model** (even at 256 px): on GPU (46–56 ms/region, ~180 ms batch 4) it causes noticeable scroll jank; on CPU XNNPACK 4t + LiteRT `1.4.2` during real Facebook scrolling it takes 240–280 ms/region (Facebook occupies the 2 big cores). Ship `conv-small` (`mv4s`).
  - **CPU + thread priority:** `Modesty.createBest()` uses CPU XNNPACK 4 threads (`useGpu = false`) to keep the GPU 100% free for smooth scrolling, and `FilterService` workers run at `THREAD_PRIORITY_LESS_FAVORABLE` (not `THREAD_PRIORITY_BACKGROUND`, which throttles inference to 250–400 ms/region on HyperOS).
- **Cover rule since beta7 (24 Dec 2026): `ModestyThresholds.coverKind`, three levels (user, 23 Dec: no "every woman" level, no men switch; a saved 4 reads as 3).** Level 1: `t_nude`
  (`t_nude_no_woman` when woman < `t_woman_seen` 0.3). Level 2: the higher `t_nude_l2` / `t_nude_no_woman_l2` OR (`woman >= 0.40` AND `strong >= t_strong`); the woman gate keeps empty
  beaches uncovered. Level 3: also `reveal` or `casual` with a woman there. Thresholds and the three sensitivities: `ml/calibrate_app.py` (balanced = at least the recall of f19 as shipped and
  fewer needless covers; strict = the paid-launch targets). `CoverRuleTest` checks the rule. The servers' schemas still want `block_men`: it is always sent as false.
- **Small-region strong threshold (user, 19 Dec 2026):** a region whose long side is <= `SMALL_STRONG_DP` (110 dp, ~300 px on
  the Redmi) needs `s.strong >= t_strong_small` (sidecar, 0.6; STRICT has none) for that Level 2 rule (`t_nude`
  unchanged). Targets WhatsApp chat-list avatars just above `AVATAR_MAX_DP` (254-268 px), half the field FP reports; with
  the phone's own scores it uncovers 6 of 26 reported FP boxes. Cost on PC (dev shrunk to ~140 px): L2 recall ~-8 pts on small regions.
- **Person gate on nudity (user, 20 Dec 2026; off since beta7, `t_nude_no_woman` does its job better):** `t_nude` covers only if `max(s.woman, s.manPartial) >= th.nudePerson`
  (sidecar `t_nude_person` 0.5; 0 = off). f13, locked v1 dev: L1 recall 97.7 -> 97.4% (1 of 305), L2 strong unchanged;
  phone views of test-only no-person images (`ml/world_views_eval.py`) 6.4 -> 4.7% covered. Not verified on the phone yet.
- App cover thresholds live next to the model (`assets/modesty_320.json`, read by `ModestyThresholds.kt`,
  written by `ml/calibrate_app.py --write`), not in code. Thresholds are per severity (guide section 7).
- Which model is installed on the phone and the latest phone timings: `ml/RUNS.md` / `ml/RESULTS.md`.

## Build
No system JDK; use the local Temurin 17:
```bash
export JAVA_HOME="/c/Users/user/.jdks/jdk-17.0.21.1+2"
cd apps/android-spike && ./gradlew assembleSpikeDebug     # internal spike (debug tools)
./gradlew assemblePlayDebug bundlePlayRelease             # Play closed-testing build
./gradlew assembleCollectorRelease                        # friends' report build (sign it, see below)
```
Flavors (spec 8.4.4, merged 17 Dec 2026): `spike` (`app.filterspike`, developer build: debug tools, no consent gate,
FP/FN error reports + optional routine full-screen capture toggle (full resolution, suspected nudity included since 19 Dec
2026, JPEG quality steps down to stay under the server's 450 KB) uploaded to private Supabase buckets, `src/spike`) and
`play` (`app.enay`, permanent Play id, consent gate, compiles no-op `src/noCollector/FlavorHooks.kt` so ZERO image
upload code ever enters Play; INTERNET is only for opt-in aggregated metrics, spec 6.2.8, `DailyMetrics.kt`). Release
signing reads `keystore.properties` (gitignored); without it, sideload builds are signed with the debug key
(`zipalign -P 16 4` + `apksigner`, build-tools 36.0.0). UI text lives only in `res/values/strings.xml`.
The model asset `modesty_320.tflite` is gitignored; build it with `ml/export_tflite.py`. All model files and their hashes: `models.sha256`; copies in the R2 bucket `my-eyes-app`. **A build needs all four** (`faces_192.tflite` and `small_child_112.tflite` since 31 Dec 2026); without the last two the app runs, but the face check is off (log: `E FilterSpike`).

## UI (Compose since 11 Dec 2026, branch `compose-ui`)
- Home, Welcome and Disclosure are Jetpack Compose (`ui/screens/`), built from `ui/components/NiComponents.kt` and
  `ui/theme/` tokens only. Design rules: `docs/design/design-system.md`; phased plan: `docs/design/compose-refactor-plan.md`.
  The accessibility overlays, `MainActivity` (spike panel) and the collector's `ReportActivity` stay plain Views; the
  collector's home card is hosted in Compose through `AndroidView` (`FlavorHooks.onHomeCreate`).
- Setup (16 Dec 2026): three steps on Home (consent, accessibility, battery). `GuideActivity`/`GuideScreen` shows a gentle
  "what to tap and why" page before the accessibility and battery settings; the accessibility guide opens only after the
  disclosure's agree, and not when the switch is already on. Step 3 shows while the filter runs and `Ui.backgroundStep` is not
  None, until "later" (`Prefs.batteryStepLater`). Steps 1 and 2 are only for a phone where the filter never ran
  (`Stats.everActive`). Since 23 Dec 2026 the welcome's button opens the disclosure directly (`play`; spike has no consent
  gate and goes home), and privacy is explained only on the disclosure: do not repeat it on the welcome, home steps or guides.
  HyperOS battery "No restrictions" does flip `isIgnoringBatteryOptimizations` (17 Dec 2026).
- **Xiaomi Autostart (phone, 17 Dec 2026):** clearing Recents (swiping our card = `SwipeUpClean`, "clear all" =
  `OneKeyClean` in `dumpsys activity exit-info`) kills our process even with battery unrestricted and even with
  `excludeFromRecents` (tried, reverted). Android then lists the service under "Crashed services" and, with MIUI op
  10008 (Autostart) off, never restarts it (100 s, no restart attempt logged); with it on, `ActivityManager` restarts
  the crashed service in ~50 s. So step 3 also shows while `Ui.autostartAllowed` is false (hidden
  `AppOpsManager.checkOpNoThrow(10008, ...)`, Xiaomi only), and once battery is fine its own guide (`GuideKind.Autostart`) opens
  `com.miui.securitycenter/com.miui.permcenter.autostart.AutoStartManagementActivity` (HyperOS app info has no Autostart
  switch). Tests: `cmd appops set <pkg> 10008 allow|ignore` works; the Autostart list UI may not reflect an adb change.
- HyperOS enable path (Redmi 13, 16 Dec 2026, collector build): Accessibility opens on the "General" tab; our service is
  under "אפליקציות שהורדת" (bottom row), then its page has two switches: "שימוש באפליקציה" (the right one) and
  "קיצור הדרך" (not needed). Turning it on shows a full-screen red "סכנה" warning: a "אני מודע לסיכונים" circle must be
  ticked and "אישור" unlocks after a 10 s countdown; no second AOSP dialog follows. Back to the app = 3 "back" presses,
  so `FilterService.returnToSetup()` brings Home back when the guide opened Settings < 10 min ago (`Prefs.a11yGuideOpenedAt`;
  not yet seen on the phone, HyperOS may block background starts). The collector asks for notifications on return.
- **What home says (25 Dec 2026):** `HomeStatus` (pure, tested) decides; "active" only when `ModelState` says that the model is loaded. A
  service that is switched on but does not run is "starting" for a minute (3 s with Autostart off), then "stopped", with a guide to
  switch it off and on. "Checked today" counts `ScoreCache.put`; the last check is every `Stats.addCovered` call, also with 0.
- Home is three pages in one activity (`HomeScreen`: Main / Settings / Info; system back returns to Main). Every
  setting and action of the old single page is still there, only moved (design-system.md section 6, branch `ui-luxury`).
- The hero lens PNGs are opaque RGB: anything drawn *behind* them is invisible. The glow is drawn on top with
  `BlendMode.Screen` (`NiHeroEmblem`).
- Phase 4 done (11 Dec 2026, after the user's phone check): the old screen layouts, `OrbView.kt`, their drawables,
  colours, styles and `Motion` animation helpers are deleted. The remaining View styles/colours serve the overlays,
  `MainActivity` and the collector.
- Fonts are bundled in `res/font/` (user approved the download, 11 Dec 2026): IBM Plex Sans Hebrew (5 weights, Hebrew +
  Latin, unified across titles and body since 15 Dec 2026 with Light 300 for Display/Headline/Ambient) and Inter (4
  weights, numbers only, ~1.7 MB unsubsetted). OFL licenses in `docs/design/fonts/`.
- Hero images: `res/drawable-nodpi/hero_lens_{active,paused}.png` and the intro's `hero_lens_{frosted,cracked}.webp`
  (Gemini edits of the active lens, pixel-aligned, originals in `docs/design/art/`), 720 px, blacks crushed to 0 (JPEG noise showed a
  faint square around the lens on OLED). Originals in `docs/design/`.
- Launcher icon: adaptive (`mipmap-anydpi-v26`), the active lens on black; PNGs made from `docs/design/hero_lens_active.jpg`.
  The Android 12+ launch splash is plain black with a blank icon (`values-v31/themes.xml`, user 11 Dec 2026: no logo on open).
- Cold start on the Redmi 13 (11 Dec 2026, `am start -W`): debug ~2.4 s, release ~1.5 s, release after
  `cmd package compile -m speed-profile` (what Play's baseline profile gives) ~0.8 s. Judge startup only on release.
- Layout direction comes from `ui_language` (`NiTheme`), like `Ui.applyLanguageDirection` for Views.
- Compose added `app.enay.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION` (androidx.core's own signature permission,
  not a user permission) to the merged manifest; no other permission changed. Debug APK 49 -> 63 MB, Play AAB ~20 MB.
- **R8 is on in release builds (31 Dec 2026; the shrunk spike build passed on the Redmi 1 Jan 2027: models on the GPU, covers, screens, restart; `play` with its consent gate not yet):** Play wants 25% of shrinking, optimization and obfuscation from Feb 2027 (for apps
  with over 10 MB of DEX). Before: 23.8 MB of DEX, obfuscation 1%. After: 3.1 MB, 94% of the classes renamed. Every JNI export of our native
  libraries still finds its class and method. `-PminifyRelease=false` builds without it. Rules: `app/proguard-rules.pro`.
- **No androidx `enableEdgeToEdge()`:** it sets the bar colours in code and SHORT_EDGES, which Play reports as deprecated in Android 15. Use
  `Ui.edgeToEdge` and the theme.

## Covers behind a menu, a dialog or a sheet (27 Dec 2026, `Behind.kt`; unit tests only, not yet on the phone)
- From API 34 only the active window is photographed. A ⋮ menu, dialog or bottom sheet with a window of its own took the covers of the screen behind it away (window event -> `clearRects`), and the photos stayed in
  sight around it until it closed. Now `FilterService.under` keeps them (window id + covers as drawn), and every scan of the new window leaves the parts that its picture does not hide (alpha < `Behind.SOLID` = 216 there, so dimmed dialog/bottom-sheet scrims at alpha ~0x80-0xB0 do not count as opaque), up to four strips a cover.
  They stand still while the sheet scrolls (`CoverBoard.Ask.still`), have no eye, and count neither for auto-skip nor in the cover log. Back in the first window they return at once, before its scan.
- **What tells a sheet from a new screen:** a window as large as the screen whose upper edge is empty. A new screen with a hole for a video that has not started has its status bar painted, so it takes the covers away as before;
  a large window that is not drawn yet shows none until its next picture. Never over the home screen (its window is empty where the wallpaper shows).
- To check on the phone: log line `behind this window: N parts of M covers stay`; `exp.txt` `behind=0` = the old way. Sheets that live in the app's own window (probably Facebook's, TikTok's comments) never had the problem.

## Covers in motion (27 Dec 2026, branch `cover-ux`; measured in a replay on the PC, not yet on the phone)
- **What Android tells:** `View` sends one scroll event 100 ms after the first motion the last one did not count, plus a frame (111 ms at 90 Hz, 117 at 60).
  So covers that move with the events take ~9 steps a second and trail by up to 100 ms of motion, and the first ~110 ms of a gesture are blind. But the event
  says exactly where the content was when it was sent (`eventTime`, uptimeMillis = the clock of the Choreographer), and no event for ~160 ms proves that it
  stands where the last one said.
- **`ScrollPath`** foretells the way between events (mean error on recorded gestures 9 px, holding the last offset 44) and knows where the content was a moment ago.
  A finger down (`touchView`) stops a fling, so it stops the forecast at once. **`CoverGlide`** makes two offsets of it, for upper and lower edges, with
  room for a wrong guess: outwards at once, inwards softly. **`CoverBoard`** keeps covers from scan to scan: the more exact measurement of each edge wins (one made in motion gets 30% of
  what it may be off as room until then), a cover that a scan takes back fades out in 140 ms, a photo that comes in at an edge is covered as it comes (up to 4:5), bars of the app are learned from photos that
  they cut, and the same picture at the same place although the content went on (a player above a list) no longer moves with the list.
- **The frame of a screenshot** shows the content ~28 ms before the capture was asked for, not at its callback 50-100 ms later: anchors are `path.offset(frameTime())`,
  taken again when the covers are applied (events that came since make it more exact). At the callback they were 40 px off on average while scrolling.
- **Sideways (29 Dec 2026, `SideScroll`, `CoverBoard.slide`; replay on the PC, and on the Redmi):** a carousel used to leave its covers behind until the next scan. Now the covers inside the scroller go along
  with its `scrollDeltaX`, forecast like the vertical way. Its bounds are asked for once a gesture on the tree worker (`event.source`); one scroller is followed at a time, because a swipe between tabs scrolls the strip of
  names too. A cover over 85% as wide as the row stays until a scan (it hides the next page meanwhile). Replay, photo that shows: rows 164 -> 20 px (slow), 137 -> 19 (flick); one photo a page 56 -> 10.
  A row whose covers fill over 80% of it stays covered to its end until the next scan (`FULL_ROW`): on the phone riding covers had left what came in open. Redmi, a Chrome row: 24 px open while moving, 70 with `slide=0`. Not with a display capture (`peekWhy` "carousel" there). Off: `exp.txt` `slide=0`. Log line `sideways: row [...] covers ride=`.
- **Covers come back with their photos (1 Jan 2027, `CoverBoard.away`; replay only, not yet on the phone):** a cover that scrolled off the screen used to be dropped by the next scan, so scrolling back fast showed the photo until the screen stopped.
  Now it is remembered in content coordinates and is there at once; the next slow scan decides. A scan in a fast scroll (wobble > 40 px) that misses a known photo does not uncover it. Forgotten on `clear()`, when a scan at rest finds
  none of the covers it should see (another page), and when the user opened the photo. Not with a display capture. Replay, three flicks down and back: 325 -> 50 px of known photos show. Off: `exp.txt` `away=0`.
  Redmi, Chrome, bc59eac (1 Jan 2027): photos that were seen whole in a slow scroll came back covered (0-130 ms open, 690-1010 without); photos that were only seen cut, in a fast flick, stayed open as before (median of all
  315 -> 128 ms, p95 the same). Such a cover came back only when the part that was seen came in, and a part cut by the app's own bar counted as the whole photo. Since then the board counts the rest in (replay under bars:
  211 -> 151 px). Redmi, 3601e08, 64 visits each, on | off: median open 0 | 368 ms, p95 767 | 886, never open 54% | 38%, over 300 ms 25% | 51%. A link to another page brought an old cover up over the new one (1 of 2 tries): a jump of more than a screen in one event forgets them (0 of 6 since).
  At rest a remembered cover whose photo is only under an app's bar (outer 12% of the screen) is taken out of sight until the content moves: one lay over Chrome's address bar for seconds.
- **Shorter time to the cover of a new photo (1 Jan 2027).** The user: never cover before the check, no mix of window and display captures, make it shorter.
  - `ScrollLook` (`exp.txt` `seen=24` dp, 0 = off): the first scroll event of a gesture comes when nothing new is in sight, and a picture taken then blocks the next for 340 ms. A picture now waits for 24 dp of new
    content, and goes out by a timer as soon as Android takes one, not with the next scroll event. A simulation with assumed times gives ~50 ms.
  - `Overlay.add` (`first=1`, 0 = off): a photo that is judged is covered at once (log `early covers:`), not after the whole scan; `setRects` still has the last word. A photo at least twice as large as the next goes to the
    model alone when there are 3 or more. Not with a display capture, a second look, the veil or a full-screen video.
  - Redmi, Facebook, both off | both on (c0b60c7, ABBA, ~108 new photos each, median/p90 ms): picture asked for -> cover 422/707 | 320/550 in slow drags, 452/609 | 345/446 in flicks, 330/524 | 266/448 in medium swipes;
    motion -> cover 423 | 387, 452 | 392, 331 | 338; 100 px in sight -> cover 1020/2510 | 949/2665, no clear gain. Our CPU +9% (more scans). About half of the time in sight passes before the picture that leads to the cover
    is asked for: earlier pictures showed only a part of the photo. The largest single cause is a clear "no" (strong median 0.03, bar 0.43)
    while ~34% of the photo is in sight, so a lower threshold would not help; then waiting between pictures. After a stop of 3 s (3601e08): 404 | 436 ms motion to cover with the changes | without, and Android's interval held up 1 of 22 first pictures.
  - Scans beside a face check are 65-110 ms slower at the same number of photos (same logs). Since then it waits for the scroll to end (`facewait=0`: at once). Measured (789b0b4): our CPU -16% in
    slow drags, -6% in flicks; the covers come only 10-35 ms sooner, within the noise. Photos that pass without a stop mostly get no face check.
- **Known, not from these changes (Redmi, 1 Jan 2027, also with `away=0` or `first=0`):** after a pull to refresh and a scroll a cover can sit 80-200 px too high for up to ~1 s, mostly when the capture took 270-400 ms or scroll events
  came 80-300 ms late (the place the app assumed for that picture, not proven); and the finder sometimes cuts one photo with a straight line behind the head into two regions, 0-14 px apart.
  New photos in a fast scroll stay open until they are classified (~0.7 s): scanning above `FAST_SCROLL_DP_S` too does not help (replay: 283 -> 273 px), only covering before classifying would.
- **Two clocks to keep apart (29 Dec 2026, Redmi 13):** a screenshot shows a place that events told ~28 ms before it was asked for (`FRAME_LAG_MS`; 29 in Chrome, 43 in YouTube, 18 in Facebook), and what our overlay draws is seen
  ~53 ms later, so covers are drawn for 25 ms ahead (`ScrollPath.lead`; replay: 10-40% less photo shows in every kind of gesture; Redmi, recorded, behind by old -> new: YouTube drags 20 -> 13 px, flicks 48 -> 26; Facebook 29 -> 23, 48 -> 8; Chrome 51 -> 47, 57 -> 37, but there up to ~45 px too far for a moment after a stop). Measure with the spike's log tag `Anchor`
  (`off / v` = ms), without a recording: the time stamps of `screenrecord` frames were 50-90 ms off and gave the wrong sign. `exp.txt`: `frame`, `lead`.
- **Chrome:** its first event after entering tells only a position; it no longer drops the covers (`Kind.FIRST`; 7 vanishes before, 0 of 15 entries after). Carousels there tell only `scrollX` (`sideways`). Tried and taken out: the WebView's
  scrollY as extra samples between the FrameLayout's distances. Both count the same px, but in three rounds flicks were not better and looked worse.
- **`ScrollReplayTest`** plays 126 recorded gestures and 84 made-up ones with the way of 26 Dec and today's, and fails if any kind of gesture shows more of a photo than before.
  In a feed: edges off their photos 31 -> 16 px (p95 137 -> 71), slips over 5 dp 17% -> 2.6% of the frames, photo that shows 121 -> 16 px. Change the constants only with it.
  Single runs are another matter: in 17 of 2,100 (every gesture at 10 timings) a strip over 24 px showed for longer than before, by 0.2 s at most (a finger rubbing to and fro, the pager).
- **Bars:** a cover used to ride over the clock until the next scan cut it. It goes under the status bar with its photo once a scan proved that the bar hides photos (`ScreenBars`: one colour
  behind the bar *and* a photo whose edge stayed there while the rest went on; one frame alone proves nothing, the page may be empty there), and ends at the bounds of an old ListView (WhatsApp).
  Never at a bar of the app that was only learned from cut photos: toolbars go away while scrolling, and the photo under them would show.
- **Look (`CoverLook`, pure; `CoverSkin`, its paints):** made on the worker from the raw frame, one small texture per surface that the GPU stretches in a single pass (before: 5-6 passes, clip path, shadow and
  a new gradient per draw). Plain = a shade of the page around the photo, by the app and not by the phone's dark mode; blurred = 6 cells with a B-spline. Corners are the photo's own, 0 when in doubt, and
  everything a round corner leaves open is checked to be page. A cover wears the look of its first scan until 25% more of its photo is seen (`Piece.dress`), so its surface lies still on the photo.
- **Cost:** covers are drawn anew on every frame while content moves *and* a cover is on the screen (before: ~9 times a second), nothing runs over a still screen, and a frame
  in which no cover moved by a pixel is not drawn. `exp.txt` `glide=0` stands at the last event, for an A/B of stuck frames on the phone.
  Measured 27 Dec 2026 on the Redmi (25 swipes a run): the app's own janky frames with / without it: Facebook 5.1, 5.6 / 5.0, 4.5%, YouTube 3.9 / 4.2%; our overlay's on YouTube 7.3 / 7.0%. No clear cost; too few covers in the Facebook runs to judge the overlay there.
  After such a test check that `exp.txt` is empty: a dropped link left `glide=0` behind, and `pkill -f 'x'` in an adb shell also kills that shell (write `[x]`).

## No emulator (user, 15 Dec 2026)
**Never start the emulator** (AVD `spike36` still exists; leave it). Every device check runs on the user's phone (below),
and only when the user asks for it, under the one-session-owns-the-phone rule. No phone connected: say so and ask; don't
fall back to the emulator. Build and JVM/PC tests need no device.
Enable the service: `adb shell settings put secure enabled_accessibility_services app.filterspike/app.filterspike.FilterService`.
Logs: `adb logcat -s FilterSpike`. adb is not on PATH: `C:/Users/user/AppData/Local/Android/Sdk/platform-tools/adb.exe`.

## Phone (Redmi 13, Android 14, HyperOS; touch it only when the user asks)
- Wireless adb: the connect port (and IP) change when developer options change; find it with
  `adb mdns services`, then `adb connect`. If the port refuses, ask the user for IP:port and a pairing code
  (`adb pair`). HyperOS also needs "Install via USB" and "USB debugging (Security settings)".
- Install over Wi-Fi (21 Dec 2026): `adb install` of the 69 MB APK failed silently or with INSTALL_FAILED_USER_RESTRICTED
  (HyperOS's install prompt timed out during the slow push). Reliable: `adb push` to `/data/local/tmp/spike.apk`, then
  `adb shell pm install -r` (prompt appears at once; warn the user first), then delete the file. In Git Bash set
  `MSYS_NO_PATHCONV=1`, or `/data/local/tmp` is rewritten to `C:/Program Files/Git/...`. After connecting once, run
  `adb tcpip 5555`: the fixed port survives the Wireless debugging switch turning itself off (until reboot).
  **When the Wi-Fi is weak: `tools/push_apk.py`** (24 Dec 2026: parts with checksums, retries, install; a plain push failed 3 times). The address changes (24 Dec: `192.168.68.138:5555` in the
  morning, `192.168.68.233:5555` in the evening): `adb mdns services` shows it. With a signal of -78 dBm the 66 MB took 10 minutes with 3 failures, and beta8 installed without a prompt.
- Installing an update can leave our accessibility service disabled. The first enable after an install often left
  `windows` empty (no app window, nothing scanned until toggled again). Re-setting `serviceInfo` (6 Dec 2026) did NOT
  fix it: still 3 of 3 installs on 6 Dec (open bug). A fallback (window id from `rootInActiveWindow` / the current app's
  events, else display capture via `EmptyWindowFallback.kt` — retrying after 3 s instead of 30 s, keeping `displayTrackOn`, clearing on fresh window IDs, and refusing full-screen fallback when `rootInActiveWindow` is `null`, `com.android.systemui`, launcher, keyguard, or an excluded banking/HMO/gov app) is in `FilterService.startScan`, unit-tested on JVM, not yet verified on the phone. Until it is,
  phone test scripts must toggle the service off and on after installing. The collector falls back to
  `rootInActiveWindow`'s package when no app event came yet (seen on the emulator after a reinstall, 10 Dec 2026).
- Toggling the service off/on via `settings put` in quick succession can leave the process with NO overlay windows while
  scans keep running (`ScanRecord rects=N`, nothing on screen, none of our windows in `dumpsys window windows`).
  Test scripts: `am force-stop app.filterspike` between off and on (open bug, 7 Dec 2026).
- 11 Dec 2026, twice: right after `adb install`, off (`""`) + force-stop + on left the service disabled: within seconds
  the system reset `enabled_accessibility_services` to null and `accessibility_enabled` to 0. Setting the list again plus
  `settings put secure accessibility_enabled 1`, without a force-stop, bound it. Always check
  `dumpsys accessibility | grep "Enabled services"` after re-enabling, not only the setting.
- Sideloaded accessibility apps hit Android 13+ "restricted settings": the user allows them in the app info menu.

## Open items (shared with `play`)
First-enable empty `windows` (above); the veil re-appearing on Instagram `reason=content` events (by the code,
content events no longer raise the veil; SMART mode not re-tested); battery (unmeasured); every touch schedules a full scan
220 ms later, except while the soft keyboard is up (14 Dec 2026, `keyboardShown()`; WhatsApp: 4 of 4 touches skipped).
`metrics.csv` has `newRegions` (regions no cache or page memory knew): a short WhatsApp check had 18 of 31 scans at 0. The "~200 ms unexplained latency" is
the debounce (phone, 14 Dec 2026): `ScanRecord.latencyMs` runs from the motion, so touch scans show latency minus
capture/convert/infer of ~250 ms (220 ms debounce); scans while scrolling start at once (residual ~18 ms).
Collector: "covered for nothing" on a real cover and the whole flow on a real phone are untested (10 Dec 2026).
- **Where slow covers come from (30 Dec 2026, scan log of a day on the Redmi, 0.6.7-spike, 697 covers that came up while scrolling, many from repeated test pages):** covered at the first
  look: ~0.7 s after the photo's first 100 px (0.3 wait for the screenshot, 0.4 capture to cover). Of 500 with a known entry time 230 took over 1 s: 128 were judged "no" while cut at the bottom
  (about half in sight), 35 had no region yet, 25 first looks, 25 judged "no" in another cut, 17 waited for the second look. The cover's look costs only ~0.03 s.
- **Faster scans while scrolling do not pay (30 Dec 2026, a trial build; its code was not merged):** the next screenshot at once instead of at the next scroll event: 343 instead of ~440 ms
  between scans, 22-24% more scans a minute, app CPU 88 -> 94% of a core in Chrome, 85 -> 97% in YouTube. On 30 photos seen both ways (same Chrome page, 3 runs each) the cover came 49 ms
  earlier in the median, and no earlier on average (+18 ms, standard error 45). Battery was not measured.
- **`monkey` turns auto-rotate on when it ends:** open apps with `am start`.

## Battery test
`tools/battery_ab.sh start|status|pull|stop` (15 Dec 2026, not yet run on the phone): needs wireless adb (USB charges).
It pushes `tools/battery_phone.sh`, which runs on the phone under `setsid nohup` (survives adb/WiFi loss): ABBA phases
(service on/off/off/on, scripted swipes in TikTok/YouTube/Facebook), sampling `current_now` + `charge_counter` every 5 s
(far finer than the % level, so 15 min phases suffice), then screen off and idle sampling overnight. It measures the Play
build by default (`SVC=`), removes every build of ours from the accessibility list in both arms, aborts below 40%, and
restores the list, auto-brightness and media volume. `pull` runs `tools/battery_report.py`. Static content still scans:
content events are rate-limited to one scan per `CONTENT_MIN_GAP_MS` (800 ms) with no "screen unchanged" check.
Since 25 Dec 2026 (`ScanPlan`, battery not measured) an event inside the gap gets one scan when the gap ends, and every content scan that
finds the same screen makes the gap longer, up to 2 s; a touch, scroll or new window sets it back.

First run (17 Dec 2026, spike build, `tools/build/battery_20261218_0345/`): sysfs `current_now` is permission-denied on
HyperOS, so the charge counter of `dumpsys battery` is used (~29.5 units per %). Scrolling: on 12.8 %/h, off 8.5 %/h,
extra +4.3 %/h (+50%), consistent across ABBA. Screen off: our app used almost no CPU (screen-off cpu ticks tiny);
the 1.7 %/h idle drain is the phone with wireless adb on, no off-baseline. Facebook janky frames 1.6% vs 0.7%; PSS ~140 MB.
Watch run (18 Dec 2026, `battery_20261218_0503/`): a playing YouTube video with the service on drained ~3x (373 vs 128
counter units/h, one on/off pair; phases 3-4 invalid, the 10 min video had ended since YouTube resumes, `&t=0` is ignored)
and YouTube janky frames rose 0.1% -> 21%: ~1 full scan per second from content events (623 `content` scans in YouTube).
Chrome reading cost ~nothing. Fixed and merged 18 Dec 2026 (`ContentChange.kt`): a content scan whose changed samples
(past a colour tolerance of 24, YouTube ambient mode tints the whole page by <= 14) all lie inside the last scan's regions
reuses those regions and sets the next content gap to `CONTENT_VIDEO_GAP_MS` (2 s). Phone: 20 of 20 video scans reused.
Re-run `battery_20261218_1051/`: on 372/500, off 378/376 units/h, ~+2 %/h, within noise; YouTube jank equal on/off; our CPU
per video minute about halved. The charge counter moves in ~1% steps (29.5 units), so a 15 min phase resolves ~4 %/h only.
TikTok's FLAG_SECURE splash raised our SecureGate and blocked the swipes; the script now answers it (`clear_gate`).
GPU + `f30g` + `cellmap_ph5` scroll run (26 Dec 2026, spike build, `tools/build/battery_20261226_2018/`): on 11.6 %/h (251 / 379 mAh/h, 93->91% and 85->82%, max 39 C), off 9.2 %/h (252 / 252 mAh/h, 90->88% and 87->85%), extra **+2.3 %/h (+25%)** vs +4.3 %/h (+50%) on CPU in Dec 17; Facebook jank 3.23/5.00% on vs 1.89/1.95% off, YouTube jank 4.60% on vs 2.17% off; PSS 208–221 MB; 2 h screen-off idle with wireless adb: 82->79% (~1.6 %/h). Active phases completed cleanly; `accelerometer_rotation` was turned on by a feed app and reset to 0 after.
That +2.3 is one step of the charge counter (levels: on -2 and -3, off -2 and -2 points), so it is weak: repeat with phases of about an hour.
The phone's battery screen ("Filter Spike < 1%") is not our cost (29 Dec 2026, read-only `dumpsys batterystats --usage`, `battery_snapshot_20261229/`): HyperOS
books CPU as 0 mAh for every app, has no GPU line, and charges the screen to the app in front. In 30.7 h on battery (10.1 h screen on) we got 1.26 "mAh" (WhatsApp 534), all
for 32 s of our own screen, while we used 1:42 h of CPU (WhatsApp 3:08 h). CPU alone is about 180-196 mAh by the power profile, ~3.7% of a full battery and ~2.3% of what
the phone drained then; GPU and the work we cause in system processes are not in it. Screen off: 37 s of our CPU in 20.6 h. Never publish the "< 1%".

## Hard-won facts (don't rediscover these)
- **WhatsApp's tree says where the images are, not which are photos** (27 Dec 2026). `WhatsAppPhotos.kt`: images inside the list count only when the list is the screen (half of it, or there is a text field); a strip of thumbnails is not. Before, a photo opened next to
  any list was never judged. `Screenshot.kt`: an opened picture (over half the screen) is asked about photo by photo when the map finds several in it. Log: `wa tree: ... lists= input= images=` and `opened picture is a screenshot`. Not checked on the phone yet.
- **Protected screens (`SecureGate`, 15 Dec 2026, phone):** `takeScreenshotOfWindow` fails with
  `ERROR_TAKE_SCREENSHOT_SECURE_WINDOW` (6) on FLAG_SECURE windows; `takeScreenshot` (display, API 30-33 or "always the
  whole screen" in the spike panel) returns them pure black with no error, so the spike's display mode tests the old-API
  path on the Redmi. WhatsApp protects a contact's photo in `QuickContactActivity` (avatar popup) and `ViewProfilePhoto`,
  but not a group's photo in the same screens. While the popup turns into the viewer one capture of the chat list
  behind it succeeded: a single good capture must not end a protected screen (two in a row, or another screen class; pure state machine in `SecureScreenState.kt`, incl. 1.5 s splash grace and 3 s back-loop guard).
  "Don't ask again" is kept per question, never per window class (28 Dec 2026; phone: profile photos pass, `media` not tried): WhatsApp has two keys, `profile` and
  `media`, and a dialog's class does not replace the screen's (`screenClass`). A window event may name any class, so the same question used to come back.
  Chrome incognito: same `ChromeTabbedActivity`, capture refused. `uiautomator dump` fails on our Compose home ("could not
  get idle state") and then `cat` prints the PREVIOUS dump: check its output line before reading the file.
- **Tap to reveal (14 Dec 2026, `Overlay.RevealButton`):** covers stay one non-touchable window; each reveal button is its
  own small touchable `TYPE_ACCESSIBILITY_OVERLAY` window, shown only when the screen is still (moving many small windows
  per scroll frame would cost a WindowManager IPC each; across consecutive swipes within 1.4 s, `BUTTON_CONTINUOUS_DELAY_MS` = 900 ms keeps them `GONE` between swipes, and `exp.txt` `eyes=0` turns them off for jank A/B). A press on our button also reaches the 1x1 outside-touch window,
  so `onTouchDown` is delayed 40 ms and dropped if a button was pressed (else untracked devices clear the covers on the
  very tap that reveals). Revealed photos are matched across scans by IoU >= 0.5 in content coordinates
  (`cover rect + anchorY`). To test the hold tier without nudity, build once with `t_nude_sure` 0 in the sidecar.
- All overlays must be `TYPE_ACCESSIBILITY_OVERLAY` (touches pass through even when opaque).
  `TYPE_APPLICATION_OVERLAY` above 80% opacity blocks touches on Android 12+.
- `takeScreenshotOfWindow` (API 34+) excludes our overlays, so the veil can stay up during capture.
  `takeScreenshot` includes them: on API 30-33 the veil comes down first, and a display capture may add
  rects but never remove them (spec 3.3.8). `adb screencap` also includes our overlays.
- **Redmi 13 performance:** GPU delegate fastest (NudeNet 92ms). XNNPACK in LiteRT 1.0.1 ignores
  `setNumThreads`, but it is still the classifier's CPU fallback (since 5 Dec): plain CPU kernels are ~4-6x
  slower (~100 ms vs 16-27 ms, Small 320). FP32 is no faster than FP16.
- Check any new model on the phone with `tools/bench_phone.sh` ("Replacing N out of N" = all ops on the GPU;
  the Hardsigmoid trap is in `ml/CLAUDE.md`).
- Fill model input from a `FloatArray` with one bulk put (6ms), never per-element `FloatBuffer.put` (170ms).
- **Scroll-scan breakdown (18 Dec 2026, spike build with `mv4s`, CPU XNNPACK 4t, phone on charger, Facebook feed, 25 swipes
  at 2 s, 13 scans, `tools/build/scroll_breakdown_1812/`; new log line `scan breakdown:` + the `classify:` line):** the model
  `run` is ~584 of the ~638 ms `inferMs` (92%): **237 ms per classified region** (32 regions) against 22 ms in
  `benchmark_model` on an idle phone (10x: Facebook holds the big cores). Everything else in that bucket (thumbs, draw,
  pixels, fill, page memory, `readPixels`) is ~25 ms. Capture ~113, region search ~153, blur 0 ms on scans with no cover but
  ~121 ms mean (up to 263) on scans with a cover (it runs after `inferMs`). Mean latency 1145 ms. YouTube home (cache hits,
  0 invoked): `inferMs` 6-13 ms. So the cost is inference under CPU contention, not input prep: next test is GPU for `mv4s`
  (22 ms in the benchmark; the CPU-only choice of 17 Dec was made for `mv4m`).
- **XNNPACK runs on ONE thread in the app (18 Dec 2026, LiteRT 1.4.2, found with `tools/scroll_ab.sh` + the `selfbench=1` knob).**
  `Interpreter.Options.numThreads = 4` has no effect: idle, back-to-back, the in-app invoke is 65.8 ms, equal to
  `benchmark_model --num_threads=1` (64.9 ms); 2/3/4 threads give 34/28/24 ms. That is why scrolling next to Facebook costs
  100-240 ms per region (the single thread competes for a core). **Not** the cause (all within noise, 6 Facebook runs, `mv4s`):
  thread priority 1/0/-4/-8, threads=2, FP16 vs FP32 weights (93 vs 103 ms in Chrome, 142 vs 143 in Facebook), cpuset
  (our process is `/foreground`, cpus 0-7). Likely cause: TFLite creates the default XNNPACK delegate before `SetNumThreads`
  (the benchmark tool passes the count to the builder). Pinning 4 threads to 2 cores is far worse (151 ms), so spare cores matter.
  Knobs for phone tests: `<files dir>/exp.txt` ("prio=0 threads=2 selfbench=1", read once per process by `Exp.kt`, spike only).
- **Parallel lanes (18 Dec 2026, `Modesty(lanes = 3)`, `exp.txt` `lanes=N`):** the one-thread XNNPACK is worked around by 3
  independent single-thread classifiers, one region each at a time (`classifyLanes`; `chunk()` returns the lane count).
  Facebook, 25 swipes, `tools/scroll_ab.sh`, classify block wall time per scan with new regions: 1 lane 280 ms (105 per
  region), 3 lanes 203 ms (67), 4 lanes 157 ms (65); `inferMs` mean 1 lane 227/308, 3 lanes 199/177, 4 lanes 142 (two runs
  each for 1 and 3); FB jank 2.6/1.3% (1 lane), 1.3/1.5% (3), 1.5% (4): not worse. A single region still takes ~65 ms (one
  thread), so scans with one new region gain nothing. The `run` figure in the `classify:` log line is now summed CPU time over
  lanes, not wall. Battery with lanes untested. The real fix is 4 threads inside one interpreter (24 ms): newer LiteRT or JNI.
- **Newer LiteRT does not fix the one-thread XNNPACK (18 Dec 2026):** `litert` 2.1.0 and 2.5.0 give the same 64-65 ms in-app
  (`selfbench`), so lanes stay. 2.x also needs `freeCompilerArgs += "-Xskip-metadata-version-check"` (Kotlin 2.0.21 vs
  metadata 2.1+) and has no `litert-gpu` / `litert-gpu-api` artifacts (no `GpuDelegate` class). Remaining idea: a JNI shim
  that creates the XNNPACK delegate with 4 threads (not tried; `libtensorflowlite_jni.so` may not export the C symbols).
- **CPU vs GPU vs hybrid, mv4s under Facebook scroll (20 Dec 2026, `exp.txt` `gpu=1` / `hybrid=1`, `tools/scroll_ab.sh`, 25 swipes, 2 runs each, phone on battery 48%):** per region CPU 4t 58/51 ms, GPU 19/20, hybrid (GPU takes 2/3 of a scan's regions, CPU 1/3, in parallel) 30/31; `inferMs` mean 158/136 vs 81/82 vs 88/84; latency mean 428/331 vs 278/282 vs 307/299 ms; gfxinfo jank 2.16/1.46% vs 2.30/2.41% vs 2.99/2.89%; legacy jank 5.8/13% vs 18/20% vs 23/21%. So the GPU is ~2.5x faster per region and ~100 ms lower latency, with a small jank cost (+~0.9 pt, 2 runs, noisy); hybrid is slower than GPU alone (the CPU third competes with Facebook) and janks more: drop it. Defaults unchanged (CPU). Open: decide GPU vs CPU by device/app (battery and other apps untested).
- **A second view for close decisions (24 Dec 2026, `ModestyThresholds.isOpen`, on when the sidecar has `look_inset`):** a region whose decision at the current level would change if its scores moved by
  `look_margin` (1.5, log-odds) is classified again with 12% of every side cut off, within the same time budget, and the mean of the two answers is what is kept (page memory included; both caches are cleared when the level or
  the sensitivity changes, since "close" depends on them). ~5% of the regions of real use, ~20 ms each; the `classify:` log line says "N looked at twice". In the app since 0.6.1 (f30g, 25 Dec 2026).
  Seen on the Redmi 13 (Chrome, three image searches, level 1 balanced): living rooms and road maps 51 photos, 1 looked at twice, no cover; swimwear 23 photos, 18 looked at twice; classification of a whole scan 103-141 ms (median), 270 ms at most.
  The user's phone stood on level 1 that day: uncovered swimwear there is right (check `modestyLevel` in `spike.xml` before calling it a miss).
  The model file and `modesty_320.json` belong together: never replace one without the other.
- **GPU is the default classifier backend since 20 Dec 2026 (`Modesty.createBest`; CPU fallback if the GPU delegate fails; `exp.txt` `gpu=0` forces CPU).** TikTok (2 runs each, cpu4 vs gpu): per region 124/76 vs 21/20 ms, latency mean 988/827 vs 574/538 ms, jank 15.5/7.9% vs 10.2/10.3%. YouTube: per region 42/45 vs 19/19 ms, latency 298/353 vs 315/265 ms, jank 1.7/2.1% vs 3.4/2.9%. Facebook default build (GPU): 20 ms per region, latency 307, jank 2.5%. Jank is mixed (TikTok better or equal, YouTube about +1 pt), latency and per-region time clearly better. Battery NOT measured: `dumpsys battery` moved 1% per run on both, `batterystats` gave no per-app figure; needs a longer run on a charger-free phone. **Found: some app in these runs (YouTube/TikTok/Facebook) turns `accelerometer_rotation` on**; `scroll_ab.sh` now resets it to 0 at the end.
- **XNNPACK shim: 4 real threads (18 Dec 2026, `src/main/cpp/xnn_shim.c`, `XnnpackDelegate.kt`).** The shim calls the C function
  `TfLiteXNNPackDelegateCreate` (exported by `libtensorflowlite_jni.so`) with `num_threads = 4` through dlsym and returns the
  pointer as an `org.tensorflow.lite.Delegate`; `Modesty` uses it with `useXNNPACK = false`. Falls back to the default
  one-thread delegate plus 3 lanes if the library or symbol is missing. Build needs NDK 27.0.12077973 + CMake 3.22.1 (AGP
  downloads them; `ndkVersion`, `externalNativeBuild` in `app/build.gradle.kts`; the .so is 16 KB aligned, checked on `play`).
  **Do not call `TfLiteXNNPackDelegateOptionsDefault` from C:** it returns the options struct by value, and calling it with
  the wrong size/ABI corrupted memory and crashed the service (the options are a zeroed 256-byte buffer with `num_threads` first).
  Idle in-app: invoke 66 -> 23 ms (selfbench), scores identical to 5 decimals vs the default delegate. Facebook scroll,
  25 swipes, 3 runs (S4/S4b/S4c) vs 1 lane / 3 lanes: classify wall per scan with new regions 152/104/107 ms vs 280 / 180-203;
  latency mean 389/287/281 ms vs 400-476 / 373-402 (median ~250-280 vs ~360); per region ~50 ms under Facebook's load
  (24 ms idle); jank 1.4-1.5% (not worse). `threads=2 lanes=2`: same (latency mean 291). Thread priority is still nice 1 for
  all 4 threads (they inherit the worker's). **Priority re-tested with the 4-thread shim (18 Dec 2026, Facebook, 25 swipes,
  6 runs):** nice 1 (2 runs) latency mean 279/307, per region 49/54 ms; nice 0 (2 runs) 306/313, 47/60; nice -4 274, 53; nice -8
  349, 53 (jank 1.8%, worse). All inside the noise, so keep nice 1 (lowest risk for the foreground app). Battery not measured
  (user, 18 Dec: later).
- **Where the motion -> cover latency goes (18 Dec 2026, `latency parts:` log line, spike build, shim 4 threads, Facebook,
  63 scroll scans, mean 303 ms / median 275):** sched 34 (screenshot interval 340 ms, debounce), capture 66 (Android's
  `takeScreenshotOfWindow`), pre 2, find 52 (of which the cell map 24-30; `PhotoRegions` rules ~20), infer 121 (155 on scans
  with new regions, 10 on the rest), tail 26 (blur + misc; in `spike` also `FlavorHooks.onFrame`, not measured apart), main 1.
  The cell map now uses the 4-thread delegate too (29-32 -> 23-24 ms; `cellthreads=1` knob). **Likely biggest waste, not yet
  fixed:** ~5.4 classifications per swipe (134 invoked in 25 swipes) for ~1-2 genuinely new photos: a photo entering from
  the bottom is classified again at every scan as more of it shows (each crop is new pixels, so page memory misses).
  Skipping or reusing those scores trades recall (a half-visible photo stays unclassified or inherits a sliver's score):
  the user's call.
- **Grown crops reuse scores (18 Dec 2026, user: do not classify the same photo again as more of it shows):**
  `PhotoMemory.getGrown` reuses a remembered photo's scores for a region that contains it, shows the same pixels over it
  and is at most 1.3x the area it was classified at (`baseArea`, so repeated growth cannot drift). The log line `page memory:`
  shows `N grown`. Facebook down/up 12 swipes: classified 58 -> 49 and 48 -> 46 (6 and 4 grown reuses). A pHash check of the
  classified regions found only 7 of 106 similar to an earlier one: most "repeats" are different photos of a grid row, so
  the saving is small. Diagnostic `classified:` log line (size, edge cut, aHash, woman score) stays in the spike build.
- **An answer on a cut photo stayed for the whole photo (28 Dec 2026, in the spike 0.6.6).** "Whole" used to mean "touches neither top nor bottom", so a photo cut by a swipe or an opening animation counted as whole, and up to 1.3x growth kept its answer for good. Now (`PhotoPlace.mayReuseGrown`, `cutThenFree`,
  `showsMore`): a grown box reuses only while it is still cut on the side where it grows; `get` and `explained` do not hand a cut photo's answer to the same photo standing free. Found by reading the code; **no report was proven to come from it**.
- **Reports kept a smaller picture than the model judged (28 Dec 2026).** Three of the needless covers of 27 Dec that the PC could not repeat are in the cover log with the same six scores: the judged picture was the whole, right one, and the PC repeats the phone on the log's 960 px crop
  (.147 / .150, .166 / .166, .259 / .241) but not on the report's half-size 512 px file (.061, .085, .131). They were f31g's errors, not the app's. Reports now keep the full-size frame and up to 960 px (`Reports.kt`). `ml/frame_gap.py`'s "fits a cut view" was a coincidence of trying 60 views.
- **Stale cover from page memory (23 Dec 2026, reproduced on the JVM, fixed, not yet seen on the phone):** after a video changed and was classified clean,
  a still strip of it matched the earlier frame's `PhotoMemory` entry and brought back that entry's cover over the whole video. `get` now checks all
  the visible part of the remembered photo, and a new score for at least half of a remembered photo evicts it. Test: `tools/test_photo_memory.py`.
  FP reports picked the SMALLEST covered region under the finger, so a report could carry the low score of a region lying under another
  region's cover; the picker now prefers the region that caused the cover (`FrameRegion.cause`).
- **Cover that flashes on an opening photo (24 Dec 2026, found and fixed on the PC, not yet seen on the phone):** a window change scans at once, so the
  first frame can be mid-animation (dimmed, shrunk, cut, low-resolution placeholder) and scores higher than the settled photo; the settle scan then took the
  cover down. The user's screenshot (a WhatsApp status ad) is uncovered at every level when settled, with f19 and f29f, and crosses thresholds in several simulated
  opening frames. On 338 locked phone regions ~11% of the uncovered photos cross in at least one of 8 simulated frames. Fix = `CoverHold.kt`: a new cover within
  `ModestyThresholds.CLEAR_MARGIN` (2 in log-odds) of its threshold waits for one more capture (~340 ms after the first; an identical screen shows it without a new
  inference). That holds back 84-96% of those simulated flashes; 81% (level 2, n=59) / 91% (level 3, n=102) of the right covers still show at once. No hold while scrolling, under a veil, for a cover
  already on screen, or on the second look itself. Log line: `second look:`. Swipe feeds report scrolls, so they are not protected.
- **Cover log (24 Dec 2026, spike only, on by default; on the phone since then; first pull that evening: 119 records, 24 refused by the second look): start here when a cover flashed or was wrong.** `CoverLog.kt` writes one record per
  cover to `filesDir/coverlog`: trigger, scores against the thresholds, time on screen, how it ended (`scan`, `denied` = the second look refused it, `motion`,
  `window`, `scrolled`, `left`) and two crops (raised / dropped). `flash` = yes when a scan of the same screen dropped it within 2 s, maybe when the screen moved in
  between; `blinks` = a motion took it down and the next scan raised it again. The life-cycle rules are in `CoverTracker.kt` (pure, `src/testSpike`). No network
  code reads that folder. Limits: 3 days, 500 records, 150 MB. View: `ml/cover_log_pull.py` -> `tools/build/cover_log/report.html`. Off: `exp.txt` `coverlog=0`.
- **Scan log (user, 29 Dec 2026, spike only, on by default; not yet run on a phone): start here when something was NOT covered.** `ScanLog.kt` writes every scan to `filesDir/scanlog/*.jsonl`, regions left uncovered included: all six scores,
  where they came from (`new`, `cache`, `memory`...), both answers of a second view, `why` (the rule that covered, or what stopped it: `no: level 3`, `no: small`, `no: woman`, `no: edge strip`, `no: low`; `ScanVerdict.kt`) and `fate`
  (`shown`, `waits`, `discarded`). A `setup` line has app version, model name and file hash, level, sensitivity, thresholds. Numbers only: no pictures, screen text or titles (the app's package name is in it); no network code reads the folder.
  Limits: 3 days, 30 MB. View: `ml/scan_log_pull.py`. Off: `exp.txt` `scanlog=0`. `reveal` alone never covers at level 2, `strong` does.
- **Two causes of covers that come and go while scrolling (phone log, 24 Dec 2026 evening, beta8; fixed in code the same night, unit tests only, not yet on the phone).** (1) *Neighbours merged:* YouTube, a post of two photos side by side (745 + 335 px wide). `PhotoRegions` split them in some
  scans and returned one 1080 px region in others, with the same page position. Split, level 3 covers both (reveal .29-.38 and .94); merged, the score is .11-.15 and both covers drop. `PhotoMemory.put` also deletes the remembered photos inside
  the wider region. So the covers settled ~5 s after the photos came in, while each scan took 0.16-0.6 s. 6 of the 13 YouTube flashes among the last 60 cover-log records ended with a wider region. (2) *Sideways swipes:* `ScrollTracker` has no x and
  `PhotoMemory` is keyed by page position, so in a Facebook carousel each cut of a photo is classified again (strong .25 at rest, .33-.69 mid-swipe, threshold .323) and a ~180 px strip at the edge scored .93, then 0 once more of it showed.
  **Fix (`PhotoPlace.kt`, pure; used by `PhotoMemory.placed`):** a photo classified whole (not cut by the top/bottom edge, not a strip) is looked for by its pixels: at its page place, up to 320 px along the scroll (events lag
  64-260 px behind the frame in that log, so page positions alone do not match) and along `ScrollTracker.x`. Whole photos that fill >= 80% of a region answer for it, no inference; a wider region no longer deletes them. A strip at one side
  (< 1/5 of the screen's width, twice as tall as wide) is covered only for nudity until more of it shows. Off in full-screen video and where our covers are in the frame. Cost: at most 8 searches a scan, ~2.4 ms on the PC when none is found;
  check `memGet` in `scan breakdown` on the phone. Log line: `regions explained by`. Not covered: a photo still entering sideways (cut, never seen whole) is judged by its cut, so it can still flash.
- **A playing video is looked at without events (24 Dec 2026, `VideoWatch.kt`, spike only, tested on the PC, not yet on the phone).** Scans came only from events, and a
  full-screen video sends few: in the cover log wrong covers on a YouTube film stayed 1.7-1.8 s, until a touch. Now every finished scan plans the next look (scan reason `watch`): 1 s while the picture
  moves, 0.5 s for the first 6 looks under a cover, a still screen twice more and then no more (every 4 s while `AudioManager.isMusicActive`). A look is a window capture plus the `frameSig` comparison;
  the model runs when >= 50% of the photo's samples changed, under a cover, or 2 s after its last run (`worthModel`; the 50% is a guess, not calibrated). A cover that a `watch` / `content` scan finds clean stays until the next look
  (~340 ms) agrees. Not on the home screen or with the keyboard up; with display capture only what is not covered is watched. Counters `Metrics.watchLooks` / `watchSkipped`, log lines `watch:`. Off: `exp.txt` `watch=0`.
  `play` has it off until battery and YouTube jank are measured (`tools/battery_ab.sh`, watch scenario).
- **Tracked covers with display capture (24 Dec 2026, `OwnCovers.kt`, for API 30-33; spike only, unit tests only, not yet on any phone).** Scroll deltas exist there too (API 28+); covers used to be dropped because the
  capture shows them. Now `startDisplayCapture` records where our covers are in the frame (`OwnInFrame`: union of their places at request and at arrival, +14 dp). Regions under them are not classified and their covers are carried; a cover whose photo was cut
  by the screen edge (`CoverRect.openTop/openBottom`) grows over the rest of it; other regions go the usual way. `ContentChange.ignoring` keeps our covers out of the "screen unchanged" test. A cover can go only by leaving the screen, a window change,
  an untracked scroll, or a **peek**: `peekWhy` (carousel, short video swiped, a tap while sound plays, >= 40% of the screen replaced in place, a cover off its photo) makes the next settled scan hide the covers for that one capture
  (~34 ms + the capture, at most 400 ms, at least 2 s apart). To test on a newer phone: capture mode `DISPLAY_ONLY` in the debug panel. Off: `exp.txt` `displaytrack=0`. Log lines `own covers in the frame`, `covers off for one capture`; counter `Metrics.peeks`.
  Unverified: Android 11-12 may allow one capture a second only (a refused peek is tried again after 2 s).
- Classifier speed (6 Dec 2026): the invoke is the cost (Large ~32 ms on the GPU), input prep only ~6 ms per region.
  `Modesty` runs a batch-4 interpreter on the GPU (`resizeInput` on the b1 model, 22 ms per image) and caches the
  GPU kernels in `codeCacheDir` (`setSerializationParams`: start 1.8 s -> 0.3 s). One GpuDelegate per interpreter.
- `PhotoRegions.find` costs ~4 ms on the PC JVM but ~40 ms (p90 ~90) on the phone (logged as `regions:`).
  `Bitmap.getPixels` is slow on the phone (per-pixel conversion, 15-45 ms per scan): read once with
  `copyPixelsToBuffer` (bytes R,G,B,A). The first find after start costs ~500 ms (cold JIT): warmed up at start.
- **PhotoRegions has one implementation: `PhotoRegions.kt`** (since 6 Dec 2026). PC scripts call
  `tools/photo_regions.py` `find_regions(img, content)`, which compiles that file for the JVM (stand-ins in
  `tools/regions_jvm/`, classes cached by source hash) and keeps one JVM server running. Change only the Kotlin;
  `tools/test_photo_regions.py` (and `--bench`) test it directly. Do not write a Python copy again.
- Texture alone misses smooth skin close-ups (no region at all): PhotoRegions "soft colour cells" fix it. Soft cells
  must not count for XY-cut pieces, or a smooth photo shreds into dozens of regions. Flat illustrations remain a gap.
- Debug model inputs (`spike` only, `src/spike/.../FlavorHooks.kt`; absent from `play`): `adb shell touch /storage/emulated/0/Android/data/app.filterspike/files/dump_next`,
  scroll once, pull `files/dump/`. FP/FN review: `tools/sample_feed.sh` + `tools/annotate_dump.py`. Dumps are
  the user's screen: keep them under `tools/build/` (gitignored). Replay rule changes on `scan.json` in Python
  before porting to Kotlin.
- Scroll events (spec 3.3.10): Chrome reports each scroll twice (FrameLayout with pixel deltas + WebView
  with scrollY): lock onto one source per gesture, or the way counts twice. WhatsApp's chat is an old ListView
  (delta 0,0, item indices only): `ListScrollProbe` measures item edges; the first child's top is clipped
  to the list's top, so use unclipped edges. Facebook's RecyclerView reports deltas. WhatsApp's doodle
  wallpaper is detected as photo regions (wasted inferences).
- **YouTube sends no scroll events without `flagIncludeNotImportantViews`** (its feed RecyclerView is not important for
  accessibility): covers stood still and jumped at the next scan (phone, 7 Dec 2026). Check `uiautomator events` vs our
  `scroll` log lines when covers lag in an app.
- Haptics audit (`dumpsys vibrator_manager`, 13 Dec 2026): an app's `View.performHapticFeedback` is played by the system and
  logged as `opPkg=android`, not the app's package: match vibrations to actions by timestamp, never filter by package.
  `adb shell input tap` produced no button haptics in Opal (real finger taps did): judge tap haptics only by hand.
  Our Compose haptics as HyperOS plays them (Redmi 13): `ContextClick`/`GestureThresholdActivate` -> TICK, `Confirm` -> CLICK,
  `LongPress` -> a double knock (1 ms, 75 ms gap, 76 ms); `TextHandleMove` is dropped. A haptic within ~150 ms of a
  LongPress cuts its second knock (`cancelled_superseded`).
- Screenshot callbacks run on `captureWorker` (14 Dec 2026): the HardwareBuffer -> ARGB copy (~10 MB) used to run on the
  UI thread that moves covers while scrolling; `done` is posted back to main. Phone A/B, YouTube home feed, 25 slow
  scrolls each (`tools/build/speedfix_1412/`, one run per build, with the two other 14 Dec fixes): scroll-scan
  latency median 277 -> 247 ms (p90 495 -> 445), our process's janky frames 12.5% -> 10.7% (p90 frame 23 -> 16 ms).
- **Smart debounce (branch `smart-debounce`, 16 Dec 2026).** A window change scans at once and a touch after
  `TOUCH_QUICK_MS` (160 ms), each no earlier than Android's ~333 ms screenshot interval allows (`captureWait()`), then a
  settle scan once touch/window/content events are quiet for 100 ms (max 600 ms). A capture whose 24x48 pixel sample,
  generation and scroll anchor equal the last applied scan's skips all scan work (`screen unchanged`, 4-13 ms).
  Phone, YouTube tab switches + slow scrolls (`tools/build/smart_debounce_1612/`, one run each): first cover after a
  window change ~145-160 ms vs ~240; static screen touches 6 of 6 skipped as unchanged; scans while scrolling 122 -> 98
  (median latency 221 -> 233 ms, within one-run noise). 80 ms for touch was too short: the scroll's first
  accessibility event comes ~130 ms after finger down, so the touch scan took the capture from 13 of 15 scrolls.
  Until 25 Dec 2026 the settle timer (100 ms) replaced the planned touch scan and undid that wait; now it leaves a planned scan alone.
- **From the code review of 25 Dec 2026, not yet checked on a phone:** an exception in a scan ends that scan only (`onWorker`), and a GPU error
  while the model runs moves it to the CPU until the process ends (`Modesty.GpuError`; a native driver crash still kills the process).
  `TYPE_WINDOWS_CHANGED` names no package: it tells that the shade hid the app window (covers go) or that the app is back (`onWindowsChanged`).
- **Covers and the keyboard (`Keyboard.kt`, 31 Dec 2026):** our overlay lies above the keyboard, so a cover of a photo that goes on behind it hid the keys. Now
  nothing is drawn over the keyboard and no eye lies on it; the covers themselves stay whole, so they are back when it closes, without a scan. Its place is the bounds of the input method's window, read at
  `TYPE_WINDOWS_CHANGED` and at every scan. Taller than 3/4 of an upright screen (a popup that takes all touches) is not believed: the last place stays. Log line `keyboard: [...] windows=[...]`.
  Redmi 13, Chrome, 18 openings and 18 closings (31 Dec 2026, recorded): a cover on the keys for 21-32 ms in the median (57 worst); in the end nothing on them, 18 of 18. The system's bounds end above the keyboard's
  own bar (2328 of 2460), so a cover stayed there for up to 1.15 s: a docked keyboard now counts down to the edge of the screen (unit test, not yet on the phone).
  Chrome sends a window event when the keyboard opens and closes, and `onMotion("window")` dropped every cover until the next scan: photos in sight for ~390-710 ms on opening (1016 worst), ~370-640 on closing.
  `KeyboardHold.kt`: the covers of the same window wait (150 ms; 350 when the event says that a pane appeared or went, `contentChangeTypes` 16 / 32, as Chrome does for every keyboard, and YouTube for panes of its
  own too), and stay until a scan (at most 1500 ms) when a keyboard shows; one that shows later brings them back. Off: `exp.txt` `keyhold=0`. Log lines `window event: id=... covers in ...`, `keyboard: N covers are back`.
  Second check (build 8ebb5b8, waits 150 / 900; 18 openings and closings): strip under the keys clean from the start; photos above the keyboard in sight 184 / 221 ms and 140 / 260 (median / worst, pages A / B; before
  713 / 1016, 391 / 498); but covers on the keys 102 / 461 and 182 / 437 (before 32 / 57, 21 / 49), because the system tells the keyboard's place late and in steps (first `keyboard:` line 95-301 ms after the event).
  So since then an opening keyboard counts at once where it stood last time (`Keyboard.Opening`), from the event on.
  Third check (0de309a with the small-children trial, 10 openings): nothing on the keys in 8 of 10, ~50 ms worst; photos above the keyboard covered until the scan, 10 of 10. The first opening after the service
  starts has no remembered place: ~0.3 s. Price: the part of a photo where the keyboard will stand shows for ~0.2 s before it is there. (24af324, one commit before, hung the main thread: never build it.)
  Known: Chrome's own autofill bar above the keys stays covered until the scan (0.6-0.9 s); on closing, the part of a photo that was behind the keyboard shows for ~0.5 s; a page left by a link while the keyboard is up
  keeps old covers for 0.45-1.1 s.
  With the keyboard open only the part of a photo that is left in sight may be judged, and its cover may go. Not checked: YouTube, Facebook, WhatsApp, other keyboards.
- **Open bug, wrong current app (31 Dec 2026, Redmi 13):** after Chrome was opened from WhatsApp, a late window event of WhatsApp set `currentPkg` back to it, for 4.5 s and once for a whole test, until Chrome sent a scroll
  event. Per-app rules (auto-skip, never-filtered apps) then follow the wrong app.
- Accessibility-tree walks are IPC (over 1 s in Chrome): never on the scan path (`treeWorker`, 40ms budget).
- **litert-gpu-api 1.0.1 has no targetSdk in its manifest**, so the merger adds `READ_PHONE_STATE` and storage
  permissions; the main manifest strips them. Check `merged_manifest/playRelease` after any dependency
  change (Data safety "No data collected" relies on zero permissions until the opt-in metrics update, spec 6.2.8; after it,
  INTERNET must be the only permission).
- **Opt-in metrics (15 Dec 2026, spec 6.2.8, docs/metrics.md schema 1):** `MetricsReport.kt` (pure, unit-tested) writes the
  report; `DailyMetrics.kt` counts in memory (saved every 30 s), keeps the finished day as pending and posts yesterday
  only, once, from the service or the home screen. No WorkManager: it adds RECEIVE_BOOT_COMPLETED/WAKE_LOCK/network-state
  permissions. The endpoint comes from `metrics.properties` (gitignored) or `-PmetricsUrl`; empty = count but never send.
  The collector has `METRICS_ENABLED=false` and keeps the old "no internet" strings as overrides. The request sets its own
  User-Agent (the default one names the Android build). A new report field = schema 2 (supabase/README.md).
  Per-app: the day's top 6 of the `ReportApps` allowlist (~30 photo-heavy apps, by covers then scans), the rest as "other";
  the allowlist must match `schema.ts` and docs/metrics.md section 4 (`MetricsReportTest.allowlistMatchesServerAndDocs`).
- **Statistics consent (0.6.7, 29 Dec 2026):** Google rejected 0.6.3 because the disclosure did not name every data type of the
  Data safety form. `disclosure_data_list` names them and stands both in the disclosure and on `MetricsConsentScreen`; a new report
  field or data type goes there too. Sharing is off until "agree" (`consentAgreed`; the old key `consent` came from a switch that was
  on in advance and is ignored), also from the settings switch. Older users are asked once from the home screen.
- **Release branches (user, 29 Dec 2026):** a Play submission is built from `release/<versionName>`, cut from `main`; only fixes go in, and they are merged back.
- **A build that is not from `main` never carries a stable version (user, 30 Dec 2026).** `app/build.gradle.kts` asks git: a commit outside `main` and `release/*`, or edited
  tracked files, gives the spike `0.6.8-dev.<commit>[.dirty]-spike` (the next version, not out yet); `main` gives `0.6.7-spike`. `git fetch` first, or a merged commit still counts as dev.
  versionCode does not change, so a stable build installs over a dev one. A build from a patched copy: `-PdevBuild=<commit>`. When bumping: `stableVersion` + `versionCode`.
- **Git tags (user, 27 Dec 2026):** every version bump gets a tag `v<versionName>`, and every bundle uploaded with `--commit`
  gets `play-<versionCode>` on the exact commit it was built from (assets included), so what is on Play can be read from git.
- **Play uploads (17 Dec 2026):** `tools/play_upload.py` (Play Developer API, service account
  `play-upload@enay-play.iam.gserviceaccount.com`, key at `~/.play/enay-play-upload.json`, outside the repo; never print it).
  Default = dry run in a discarded edit; `--commit` publishes to the track (ask the user first); `--check` lists tracks.
  The upload goes in parts and continues after a dropped connection (24 Dec 2026).
  `tools/play_listing.py` puts the listing texts of `docs/play/play-console.md` and `docs/play/screenshots/*.png` on Play (dry run by default). On 24 Dec 2026
  it got as far as the validation and stopped with a 403: "Manage store presence" was granted that evening but listing changes were still refused 10+ minutes later (an empty edit validates). Never run it next to `play_upload.py`: a new edit deletes the open one.
  One Play edit at a time: opening a new one (even `--check`) deletes the open one, so never run two of these scripts together (24 Dec 2026).
  The account may only release to testing tracks of `app.enay`, never production. versionCode 2 was already on internal.
  Since 17 Dec 2026 it also has "Manage policy declarations": `tools/play_data_safety.py` submits Data safety from
  `docs/play/data_safety.csv` (exported from the console; the API has no read call and replaces the whole declaration).
- LiteRT 1.0.1 x86_64 `.so` files are 4 KB aligned (Play rejects): release builds ship ARM ABIs only.
- HyperOS ignores `ACTION_ACCESSIBILITY_DETAILS_SETTINGS` and opens the general accessibility list.
- Hebrew string resources: real newlines collapse, use `\n`; Latin text inside RTL needs `BidiFormatter.unicodeWrap`.
- AGP downloads a missing SDK platform by itself when the license file exists.
- **`tools/build` was wiped on 10 Dec 2026** (a `worktree remove --force`) and partly recovered: `tools/build/RECOVERY.md`.
  Raw phone dumps (`phone_test`) and the clean cell-map screens are lost.
- Facebook search deep links (`facebook.com/search/posts?q=`) open the personal home feed, not search results (22 Dec 2026): never collect training screens from Facebook this way.
