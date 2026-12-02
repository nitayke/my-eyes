# CLAUDE.md

On-device (Edge AI) image filtering for Android, aimed at the Israeli religious / self-control
audience. Screenshots are taken through an AccessibilityService, NudeNet runs locally, and
matte or frosted overlays cover what it finds. No image ever leaves the device in user builds.

- **Product spec (source of truth):** [docs/spec.md](docs/spec.md) (Hebrew). Section numbers are
  stable; refer to them ("spec 3.3.10"). Sections marked 🆕 were added after the original PDF.
- **Open decisions:** spec chapter 8 (product name, strictness level, AGPL, Play Store).
- **Working name only:** "My Eyes" is NOT the final name (spec 8.1). Keep identifiers neutral
  (`app.filterspike`); don't bake the name into packages, bundle ids or UI strings.

## Current status (Dec 2026) and next steps

**Where things stand**
- `apps/android-spike` runs on the user's Redmi 13 (Android 14, HyperOS) over wireless adb.
  Pipeline: GPU NudeNet; photo-region tiling (≤4 tiles at ≥0.6 scale); photo context in a
  chain; a support rule for explicit detections; frosted veil with window capture (peek 0).
- Instagram review (32 screens, spec 3.3.6.2): no remaining FP pattern. **Main gap: NudeNet
  can't measure modesty** (a deep-V dress scored lower than a T-shirt).
- **Decided (updated Dec 2026):** one own "exposure scale" classifier (sleeves … nudity) that runs
  on whole photo regions/tiles, with no face or person detector: immodest photos often have no face.
  It later replaces NudeNet, which removes AGPL from the APK. Must be fast on weak phones: INT8,
  256–320px input, ≤60ms CPU-only on the G85. Stage 0 (SigLIP on stored crops, PC only): AUC 0.94
  zero-shot, 0.97–0.99 linear probe on 23 labeled body crops. Stage 0b on 369 public images
  labeled by Gemini: whole-image zero-shot is weak (0.58–0.67), a trained probe works (SigLIP 0.84–0.87),
  and MobileNetV3-Small needs 320px (frozen 0.75–0.78 vs 0.58–0.67 at 160). Next: stage 1 (plan §5).
  `GEMINI_API_KEY` is set and works. The developer allowed sending their OWN phone dumps to Gemini
  (labeling and training); user builds still never upload. Stage 0c: probes trained on Open Images
  transfer poorly to the feed (level 2 AUC 0.64), and two Gemini models agree 93% at level 2, so
  stage 1 needs feed data and consensus labels. Data: public sources plus the developer's own feed
  dumps, labeled with Gemini; never data from other users.
  Full plan: [docs/ml-modesty-plan.md](docs/ml-modesty-plan.md). Meanwhile 0.5 goes to 1–2 friends.

**Next steps, in order**
1. Build training data without the phone (plan §6): Fashionpedia (commercial-OK image licenses only;
   map human attributes to the v2 visible-skin questions), Open Images train (swimwear/underwear),
   fake feed screenshots with label-independent placement. No Gemini image generation (developer's
   decision). Gemini labels with prompt v2 (`--prompt-version 2`) where human labels are missing.
   Phone dumps: test set only (a few hundred). The user is short on Claude usage: work lean.
2. Stage 1 per plan §5: Open Images train + Fashionpedia + feed tiles, screenshot augmentations,
   fine-tune a student at 320 with SigLIP distillation, compare student sizes, export LiteRT INT8,
   measure on the phone. Hold out a feed eval set that is never trained on.
3. Integrate the classifier into the spike behind a setting, then compare on the stored dumps.
   `ml/` scripts so far: `fetch_sources.py`, `label_gemini.py`, `exp0_*.py` (see `ml/README.md`).
- Spike open items: ~200ms of unexplained latency on Instagram (suspect: screenshot rate limit or
  waiting on an in-flight scan; check `Metrics.throttled`), battery measurement, short video,
  an Android 11–13 device.
- Map of attributes to levels needs the user's sign-off (spec 8.5).

## Talking to the user
- The user writes in Hebrew. Answer in Hebrew; code, identifiers and commit messages in English.
- The spec and user-facing docs are Hebrew. Code comments and this file are English.

## Repository layout

```
docs/
  spec.md              product spec, roadmap, KPIs, open questions (keep it updated)
  ml-modesty-plan.md   decided plan for the 0.6 modesty classifier (data, Gemini labeling, training)
  archive/spec-v1.pdf  original exported spec, do not edit
apps/
  android-spike/       week-1 technical spike (spec 7.1.0), plain Views, not the real app
  # planned:
  # android/           the real 0.5+ app (Kotlin + Compose, Gradle flavors: collector / prod)
  # web/               Next.js accountability-partner / parent dashboard (spec 5.1.6, 5.2.4)
supabase/              # planned: schema, edge functions (spec 4.3.4)
ml/                    # planned: modesty classifier pipeline (docs/ml-modesty-plan.md), later spec 6
```

Put new components in these locations. Each app owns its own build and README.

## android-spike

What it is: the full loop in one AccessibilityService. Motion (finger-down / scroll / window
change), then drop rects and maybe show a veil, then debounce, then capture, then 2 overlapping
tiles, then NudeNet, then rules, then padded and merged rects. Every stage is timed into `Metrics`.

| File | Role |
|---|---|
| `FilterService.kt` | event handling, scheduling, capture (window vs display), pipeline |
| `Overlay.kt` | 3 `TYPE_ACCESSIBILITY_OVERLAY` windows: rects, frosted veil, 1×1 touch watcher |
| `Detector.kt` | LiteRT interpreter, NudeNet preprocessing, decode, NMS |
| `PhotoRegions.kt` | finds photo-like regions by texture, adaptive tiling (spec 3.3.3.1) |
| `Rules.kt` | thresholds, local male-context check, photo context (spec 3.3.6.1), padding, min size, merging |
| `Metrics.kt` | per-scan timing, summary, `metrics.csv` |
| `tools/convert_nudenet.py` | ONNX to LiteRT FP16, verified against onnxruntime |
| `tools/photo_regions.py` | Python twin of `PhotoRegions.kt`; tune it on screenshots, then port. Keep both identical |
| `tools/tiling_experiment.py` | compares crop strategies on a screenshot with the ONNX model |
| `tools/sample_feed.sh` | scrolls the phone and pulls a clean-frame dump + decisions per screen |
| `tools/annotate_dump.py` | draws a dump (regions, tiles, kept/dropped detections, covers) for FP/FN review |

### Build (Windows, Git Bash)

There is no system JDK. Use the local Temurin 17:

```bash
export JAVA_HOME="/c/Users/user/.jdks/jdk-17.0.21.1+2"
cd apps/android-spike && ./gradlew assembleDebug
```

The model `app/src/main/assets/nudenet_320n.tflite` is gitignored (AGPL weights, 6 MB). Its
sidecar `nudenet_320n.json` is committed. Regenerate both with Python 3.12 (TensorFlow has no
wheels for 3.13+):

```bash
cd apps/android-spike
py -3.12 -m venv .venv-convert
.venv-convert/Scripts/python -m pip install cmake
PATH="$(pwd)/.venv-convert/Scripts:$PATH" .venv-convert/Scripts/python -m pip install -r tools/requirements-convert.txt
.venv-convert/Scripts/python tools/convert_nudenet.py
```

### Testing on the emulator
- AVD `spike36` (API 36, x86_64, Play image) exists in `~/.android/avd`. Start it with
  `emulator -avd spike36 -no-snapshot -no-boot-anim -gpu swiftshader_indirect`.
- Enable the service without UI:
  `adb shell settings put secure enabled_accessibility_services app.filterspike/app.filterspike.FilterService`
- Logs: `adb logcat -s FilterSpike`. In Git Bash set `MSYS_NO_PATHCONV=1` before `adb shell` commands
  that contain `/sdcard/...` paths.
- Chrome on a fresh emulator stops at a first-run terms screen. Don't accept terms on the user's
  behalf; scroll the launcher or another app instead.
- Emulator inference is ~1 s per scan (x86, no acceleration). Real timings only come from a phone.

## Phone access (wireless adb)
- Pairing to the Redmi 13 persists, but the connect port changes whenever developer options change.
  Find it with `adb mdns services` (address `192.168.2.38:<port>`), then `adb connect`.
- Ask the user before scrolling their own feeds. They allowed it for the Instagram review, but
  that permission doesn't automatically carry over to new sessions.

## Hard-won facts (don't rediscover these)
- **onnx2tf scrambles the YOLOv8 box decode.** The converter removes the head's final Concat
  (boxes and scores become separate outputs), detects the box layout against onnxruntime, and writes
  `nudenet_320n.json` (`{"boxLayout": "halfwh_doublec"}` = `[w/2, h/2, 2cx, 2cy]`). `Detector`
  reads it. Always ship the `.json` next to the `.tflite`.
- onnx2tf downloads a pickled sample `.npy` unless one exists in its cwd. The converter writes a
  local random one. Never enable `allow_pickle` for downloaded data.
- The shipped `320n.onnx` has dynamic H/W. The converter fixes it to 1×3×320×320 and runs onnxsim.
- NudeNet v3 label order is the `Label` enum in `Detector.kt`. Preprocessing: keep aspect, black
  pad right/bottom, RGB 0..1.
- All overlays must be `TYPE_ACCESSIBILITY_OVERLAY`. Those are trusted, so touches pass through even
  when opaque. `TYPE_APPLICATION_OVERLAY` above 80% opacity blocks touches on Android 12+.
- `takeScreenshotOfWindow` (API 34+) excludes our overlays, which is what makes "veil stays up
  during capture" possible. `takeScreenshot` (display) includes them, so on API 30–33 the veil must
  come down first, and a display capture may add rects but never remove them (spec 3.3.8).
- **Performance on a real phone (Redmi 13, Helio G85).** The GPU delegate is fastest (model 92ms,
  pipeline ~124ms for 2 tiles). XNNPACK in LiteRT 1.0.1 ignored `setNumThreads` (329ms at 1 or 4
  threads); plain CPU kernels with 4–8 threads took 214–238ms. FP32 is no faster than FP16.
  `Detector.createBest()` tries the GPU first and falls back to CPU without XNNPACK.
- **Object size in the model input is what matters.** Two full-width tiles (×0.26) detected nothing
  in a group photo; cropping to the photo (×0.6) found every person. Don't reach for a new model
  before checking the scale things arrive at (`tools/tiling_experiment.py`).
- NudeNet scores swing a lot with tile framing (0.29 to 0.63 for the same figure). Before blaming
  the backend, dump the model's actual inputs: `adb shell touch
  /storage/emulated/0/Android/data/app.filterspike/files/dump_next`, scroll once, then pull `files/dump/`
  and score the PNGs with ONNX on the PC. The GPU output already matched ONNX exactly.
- **FP/FN review loop:** `bash tools/sample_feed.sh tools/build/exp/<name> 12 <adb serial>`, then
  `python tools/annotate_dump.py tools/build/exp/<name>/* --sheet sheet.png`. Each dump has the
  clean window capture (our overlays excluded) and `scan.json` with every decision. Dumps are the
  user's screen: keep them under `tools/build/` (gitignored), never commit them.
- Replay rule changes on stored `scan.json` detections in Python before porting to Kotlin.
- NudeNet does not measure modesty (a deep-V dress scored breast_covered 0.24, a plain T-shirt
  0.37). Don't try to fix modesty FNs with thresholds; see spec 3.3.6.2 / 8.2.
- Screenshots taken with `adb screencap` include our overlays. For clean test images, disable the
  service for a moment (`settings put secure enabled_accessibility_services '""'`), then re-enable.
- Never fill model input with per-element `FloatBuffer.put` (170ms). Fill a `FloatArray`, then do
  one bulk put (6ms). The same applies to reading outputs.
- Accessibility-tree walks are IPC and can take over 1 s in Chrome. Never do them on the scan
  path; `refreshMediaDense` runs them on `treeWorker` with a 40ms budget.
- Phone testing over wireless adb works. Xiaomi/HyperOS additionally needs "Install via USB" and
  "USB debugging (Security settings)" turned on, or installs and `input`/`settings put` are refused.
  The wireless port changes when developer options change; find it with `adb mdns services`.
- Don't take screenshots of the user's own feeds (Instagram etc.). Test with public pages
  (Wikipedia) and read timings from logcat (`ScanRecord`, `raw:` lines).
- Verified on the API 36 emulator: blur-behind works on an accessibility overlay (it also blurs the
  status bar); window capture under the veil gives `peekMs=0`; `ACTION_OUTSIDE` arrives.
- Not yet verified: real detections/rects on content, phone timings, screenshot rate limits,
  `ACTION_OUTSIDE` across manufacturers.

## Product rules that code must respect
- **Privacy:** user/beta builds never upload images. Image upload code exists only in a separate
  `collector` Gradle flavor and must not be compiled into other flavors (spec 6.2.2).
- No overlay at all in banking, payment, HMO and government apps (tapjacking, spec 3.2.4).
- Rects never chase scrolling content. In motion: no rects, optional fixed veil (spec 3.3.10).
- No on-device online learning; thresholds change only through reviewed batches (spec 3.3.9).
- Self-control (1.0) never fights the user; hermetic lock-down is 2.0 only (spec 1.2.3).

## Keeping docs current
- When a decision changes or something is verified on a device, update `docs/spec.md` in the same
  commit: the relevant section, the KPI table (2.3.1) and the open questions (8).
- When you learn a non-obvious build or tooling fact, add it under "Hard-won facts" above.
