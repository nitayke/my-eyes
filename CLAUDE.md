# CLAUDE.md

On-device (Edge AI) image filtering for Android, aimed at the Israeli religious / self-control
audience. Screenshots are taken through an AccessibilityService, NudeNet runs locally, and
matte or frosted overlays cover what it finds. No image ever leaves the device in user builds.

- **Product spec (source of truth):** [docs/spec.md](docs/spec.md) (Hebrew). Section numbers are
  stable; refer to them ("spec 3.3.10"). Sections marked 🆕 were added after the original PDF.
- **Open decisions:** spec chapter 8 (product name, strictness level, AGPL, Play Store).
- **Business model (spec 1.4, 3 Dec 2026):** list ~14.90 ILS/month, launch 9.90 (decided), level 1 + DNS free, paid
  levels 2-4 / accountability. No paid build may contain NudeNet. Play Store strategy: spec 8.4.2 (HaramBlur is on Play with the same mechanism). Later: win HaramBlur users globally (1.4.4).
- **Working name only:** "My Eyes" is NOT the final name (spec 8.1). Keep identifiers neutral
  (`app.filterspike`); don't bake the name into packages, bundle ids or UI strings.

## Current status (3 Dec 2026) and next steps

**Where things stand**
- `apps/android-spike` runs on the user's Redmi 13 (Android 14, HyperOS) over wireless adb.
  Pipeline: GPU NudeNet + **our own exposure classifier** (`Modesty.kt`) on every photo region
  (largest 4). Settings: modesty level 0-4 (0 off, 1 nudity, 2 revealing/swimwear, 3 also short
  sleeves/above knee, 4 every woman) + "block men" toggle (off). NudeNet stays as a safety net until
  our nudity recall is shown to match it; the goal is to remove it (AGPL, user's explicit wish).
- **Classifier (plan: [docs/ml-modesty-plan.md](docs/ml-modesty-plan.md)):** MobileNetV3-Small,
  320px letterbox, 5 sigmoid outputs `t_woman, t_casual, t_reveal, t_manpart, t_nude`
  (`ml/dataset.py` TARGETS). Levels are defined by VISIBLE SKIN (approved, plan section 4).
  Classification only, the whole region is covered; no detector. Phone: 30-56ms/region, FP32 LiteRT 4.8MB.
- **Latency budget (user, 3 Dec):** an Instagram grid of 9 thumbnails must be fully classified in
  under 1 s on the Redmi 13, even with a bigger model (cascade / batching / lower input size for
  thumbnails / INT8). A nude photo must never be visible at all (cover before classify).
- **User priority: recall first.** Missing a revealing/nude photo is unacceptable; extra covers are
  OK; confusing level 2 with 3 is OK. App thresholds (`FilterService.THR_*`) are recall-first:
  reveal 0.4, level 2 also covers casual >= 0.7, nude 0.3. v1 on the 274-region test: level 2 recall
  98% but 36% false covers. Reducing false covers at ~98% recall is the main open problem.
- Installed on the phone: v1 (4 outputs). The user wants the phone left alone until a model trained
  on much more diverse data is ready: do not scroll their feeds or install without asking.

**Training pipeline (all in `ml/`, commands in `ml/README.md`)**
- Data (~26k public images, ~1.5GB under `ml/data/`, gitignored): Fashionpedia commercial-license
  images (`extract_fashionpedia.py`; human attributes used as POSITIVES only, absence is not
  evidence), Open Images labels + boxes (`build_openimages.py`, `build_oi_boxes.py`), no-people
  negatives (`fetch_negatives.py`), man-only photos (`fetch_men.py`), Wikimedia Commons by category
  incl. adult nudity (`fetch_commons.py`: blocked subcategory words + strict SigLIP child gate,
  photos only, never viewed by the assistant), phone-sized screenshots of public sites
  (`web_shots.py`, Playwright). No porn datasets (no consent, minor risk): the user agreed.
- Teacher: SigLIP-base embeddings (cache `ml/out/emb_siglip.npz`) + linear heads (`teacher.py
  embed|fit|pick N`); writes `ml/out/soft_labels.jsonl`. Child gate drops untrusted p_child > 0.3.
- Student: `train_student.py` (hard labels where known, teacher soft labels elsewhere; positive
  loss weights `--pos-weight 1,1.5,3,2,4`; label-independent fake-screenshot augmentation;
  runs on CUDA when available). `calibrate.py` sweeps thresholds; `export_tflite.py onnx|tflite`
  (FP32, verified vs torch).
- **Test set (never trained on):** `dataset.feed_test()` = feed + feed2 (61 + 59 regions from the
  user's phone dumps, LOCAL ONLY) + `web_test` (168 public-site crops) + every 6th Commons file
  (`is_holdout`). Labels = two Gemini models agreeing (prompt v2).
- **Gemini budget:** ~$5 spent before 3 Dec 2026 noon. **New allowance (user, 3 Dec): up to $10
  more**, to be spent where errors are (hard cases, screenshot-like crops, a larger test set), in
  batches of ~1,500 with a fast-loop check after each batch; stop a source when it stops helping.
  Prefer `gemini-3.5-flash-lite` (~$0.0008/img) for training labels; test labels need two models
  agreeing. Never generate images with Gemini (user's decision). Gemini may refuse nude images:
  nudity labels come from Commons categories.
- **Kaggle GPU (free T4):** user `nitayke`; token in `~/.kaggle/access_token` (never print it; it
  was pasted in chat once, suggest rotating). Private dataset `nitayke/modesty-train-data` = the
  `ml/kaggle_pack.py` output (public training data + the whole test set; the user allowed
  uploading their feed/feed2 region crops there on 3 Dec 2026, as TEST only, never training; raw dumps
  under `apps/.../tools/build` still never leave the PC). Job
  `nitayke/modesty-student-train` (`ml/kaggle_kernel/`: `kaggle kernels push -p .`; results:
  `kaggle kernels output nitayke/modesty-student-train -p ml/out/kaggle_out`). Compare models with `ml/eval_report.py` (FPR at 95/98% recall per level,
  appends to `ml/out/progress.md`).
- **Fast-loop result (3 Dec 2026, `ml/ablate.py`, SigLIP-base heads, test = 630 rows incl.
  web_test2 + nudity test):** old data reveal 0.905 / casual 0.879 / nude_test 0.920 -> all new data
  reveal 0.957 [0.93-0.97] / casual 0.957 / woman 0.966 / nude_test 0.942 (NudeNet 0.907 on the same
  nudity test). Biggest single gain: Gemini labels on screenshot-like web crops (`web_train2`,
  +0.036 reveal, +0.058 casual); Commons nudity +0.022 on nude_test. Spend labels on web crops.
- Results so far (test AUC): teacher v2 reveal 0.923, casual 0.905, nude 0.978, manpart 0.972.
  Student v1 (4 outputs) reveal 0.914 on 274 regions. Student v2 (5 outputs) was training on CPU
  (`ml/out/train_v2.log`, `ml/out/student_v2/`) and on Kaggle (version 1) when this was written.

- **Paid-launch targets: spec 2.3.4** (measured on the model that runs on the phone): L1 nudity recall >=99% with
  <=10% false covers; L2 recall >=97% with <=10% "annoying" covers (no woman / modest woman; short sleeves
  covered at L2 don't count). 3 Dec, base teacher: L2 annoying covers 41% at 98% recall on whole regions.
- **Sub-tiles (3 Dec, biggest single gain so far):** ~40% of hard L2 misses were regions mixing several photos
  and text (the woman fills a small part of the input). Score = max(whole region, 4 corner tiles 60%x60%):
  L2 AUC 0.954 -> 0.974 (paired gain 0.02 [0.008-0.033]), annoying covers at 98% recall 41% -> 23%.
  Tile only large regions (latency). Embeddings: `ml/out/emb_test_tiles.npz`.
- web_train3 (773 more Gemini-labeled web crops) moved the base teacher only inside the CI: web crops are
  saturated for SigLIP-base heads; don't buy more of them until the teacher changes.

**ML process rules (learned the hard way, 3 Dec 2026). Follow them before any training run.**
- **Never train a student to find out whether a data or label change helps.** The student almost
  never beats its teacher (student 0.88-0.90 vs teacher 0.92 on reveal). First run the fast loop
  on the PC: `ml/ablate.py` (SigLIP-base heads with/without each source) or `ml/teacher_heads.py`
  (so400m embeddings from Kaggle). Minutes, not hours. Train a student only when the teacher
  improves beyond the 95% bootstrap interval (`exp0_eval.auc_ci`).
- **Every number gets a confidence interval.** With ~115 level-2 positives, AUC moves +-0.02-0.03 by
  chance; Kaggle epoch-to-epoch swings of 0.84-0.90 were noise. Don't celebrate or panic inside the CI.
- **Error analysis before data collection.** Break results down per category/group (bikini vs nude,
  sleeveless vs t-shirt, men). The nudity breakdown showed in one minute what aggregate AUC hid:
  our nude output fired on 79% of bikinis and caught only 31% of nude men.
- **Small test sets lie.** On 37 nude positives our model "matched" NudeNet (0.912 vs 0.908); on
  169 positives + hard negatives (`ml/data/nude_test`, `ml/nudenet_compare.py`) it was 0.71 vs 0.91.
- **A bigger teacher is not automatically better.** so400m heads scored BELOW SigLIP-base (woman
  0.86 vs 0.96) because 7.5k trusted "no person" negatives turned the heads into person detectors.
  Cap the weight share of no-person negatives (`teacher_heads.py` variants) and always compare
  teachers on the same test rows.
- **Kaggle datasets:** `datasets status` says "ready" for the OLD version while a new one is still
  processing. Wait until `datasets list --mine` shows the new lastUpdated before pushing a kernel,
  and check the row/test counts in the kernel log (the first teacher run silently used old data).
- **The bottleneck is trusted labels, not model size.** Weak positives-only labels (Fashionpedia,
  Open Images) cap the teacher. Cheap Gemini labels on uncertain/hard cases are the best ROI.

**Next steps, in order (agreed with the user)**
1. Finish the Kaggle run, evaluate locally, pick the best of CPU v2 / Kaggle, export, build APK.
2. On Kaggle: 50-100k diverse Open Images train photos (everyday, not catalog), pseudo-labeled by
   a stronger teacher (SigLIP so400m on GPU), downloaded inside Kaggle (PC disk is tight); retrain
   the student there. Save the free GPU quota (~30 h/week): download in a CPU-only session, run the
   big teacher ONCE on GPU and save its embeddings/soft labels as a Kaggle dataset, then reuse them
   for every student run (~30-60 min GPU each).
3. Train also on FULL phone-sized screenshots (not only region crops), and in the app classify the
   whole screen (2 tiles) when PhotoRegions finds no region but the screen looks photographic.
- Then: INT8 + speed on the phone; a nudity check against NudeNet in real use (log disagreements,
  never images); remove NudeNet when recall matches.
- Spike open items: the veil keeps re-appearing on Instagram `reason=content` events (autoplay)
  even without scrolling (probably veil only on scroll); ~200ms unexplained latency; battery.

## Git
- Commit directly on `main`. Do not create feature branches (the developer's explicit choice;
  it overrides any default "branch first" guidance). Commit and push only when asked.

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
cd apps/android-spike && ./gradlew assembleSpikeDebug     # internal spike (NudeNet, debug tools)
./gradlew assemblePlayDebug bundlePlayRelease             # Play closed-testing build
```

Two flavors (spec 8.4.4): `spike` (`app.filterspike`, NudeNet, dumps, no consent gate) and `play`
(`app.imagefilter`, permanent Play id, no NudeNet, disclosure + consent before the service does
anything, no permissions at all). Release signing reads `keystore.properties` (gitignored); Play
drafts and the user's checklist are in `docs/play/`. UI text lives only in `res/values/strings.xml`
(Hebrew default); a new language is a `values-xx` folder.

The model `app/src/spike/assets/nudenet_320n.tflite` is gitignored (AGPL weights, 6 MB). Its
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
- **litert-gpu-api 1.0.1 has a manifest without targetSdk**, so the merger silently adds
  `READ_PHONE_STATE` and storage permissions. The main manifest strips them with
  `tools:node="remove"`; check `merged_manifest/playRelease` after any dependency change (the Play
  build must stay permission-free: Data safety "No data collected" relies on it).
- LiteRT 1.0.1 arm64 `.so` files are 16 KB aligned, x86_64 ones are 4 KB (Play rejects that for
  targetSdk 35+). Release builds ship ARM ABIs only; debug keeps x86_64 for the emulator.
- `Settings.ACTION_ACCESSIBILITY_DETAILS_SETTINGS` is not in the public SDK; the hidden action
  string works on AOSP but HyperOS falls back to the general accessibility list (verified 3 Dec).
- Hebrew in a string resource: real newlines collapse to spaces; use `
`. Latin text inside an RTL
  sentence (version names) needs `BidiFormatter.unicodeWrap`.
- AGP downloads a missing SDK platform (36) by itself when the license file exists; no sdkmanager.
- ML on this PC: no CUDA (i7-8550U, UHD 620). A student epoch of 12-14k images at 320 takes
  15-20 min on CPU; SigLIP-base embedding about 5 img/s. Use Kaggle for heavy work. Disk is tight
  (~20GB free): store images at max side 512 and delete archives after extraction.
- Kaggle CLI 2.x on Windows: `datasets create -p <relative path>` breaks (mixed separators); run it
  from inside the folder with `-p .`. It needs the `six` package. New tokens are `KGAT_...` in
  `~/.kaggle/access_token`.
- transformers 5: `get_image_features`/`get_text_features` return an output object; use
  `.pooler_output` (`exp0_zero_shot.feats`). SigLIP text needs `padding="max_length"`.
- Python `open(p, "w")` on Windows writes CRLF; pass `newline="\n"` when rewriting repo files.
- Gemini API: Flash about $0.0017/image, Flash-Lite about $0.0008/image (~1,450 input tokens per
  image). Two Gemini models disagree ~7% on garment categories but ~2% with the visible-skin prompt v2.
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
