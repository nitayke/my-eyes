# CLAUDE.md

> **LANGUAGE, FIRST RULE: write to the user ONLY in Hebrew.** This includes every short line between tool
> calls ("checking X now:"), status notes, tables and recaps. Tool output, code and logs are English;
> that is exactly when replies drift into English, so check the language of every line before sending.
> Code, identifiers, paths, commands and commit messages stay English.

On-device (Edge AI) image filtering for Android, aimed at the Israeli religious / self-control
audience. Screenshots are taken through an AccessibilityService, our exposure classifier runs locally,
and opaque overlays cover what it finds. No image ever leaves the device in user builds.

- **Product spec (source of truth):** [docs/spec.md](docs/spec.md) (Hebrew). Section numbers are
  stable; refer to them ("spec 3.3.10"). Sections marked 🆕 were added after the original PDF.
  Business model, pricing and payments: spec 1.4. Use cases (per app, training + display): spec 4.5.
  Open decisions: spec chapter 8.
- **Working name only:** "My Eyes" is NOT the final name (spec 8.1). Keep identifiers neutral;
  don't bake the name into packages, bundle ids or UI strings.
- **NudeNet (AGPL) is out of every build** since 7 Dec 2026 (v7 alone: 98.1% nude recall; NudeNet added one image,
  `ml/RESULTS.md`). It stays only as a PC benchmark (`ml/nudenet_compare.py`). Never ship it again.

## Talking to the user
- The user writes in Hebrew. **Every reply to a Hebrew message is entirely in Hebrew**: status updates,
  tables, recaps, wrap-up text, mid-task notes, short one-liners and answers to background events
  included. Only code, identifiers, file paths, commands and commit messages stay in English.
- The spec and user-facing docs are Hebrew. Code comments, this file and `ml/RESULTS.md` are English.

## Git
- Small, quick changes (docs, one-line fixes, results) go directly on `main`.
- Longer work or experiments that touch shared code (e.g. `PhotoRegions.kt`, `FilterService.kt`, training code)
  run in their own git worktree on their own branch (developer's decision, 6 Dec 2026), so parallel sessions
  never build, test or commit each other's half-done edits: `git worktree add ../my-eyes-<topic> -b <topic>`,
  then link the gitignored heavy dirs instead of copying them (`ml/data`, `ml/out`, `apps/android-spike/tools/build`,
  `apps/android-spike/app/src/main/assets/*.tflite`; `mklink /J` on Windows) and use the main `ml/.venv`.
  Merge into `main` when the work is tested; delete the worktree after. **Before deleting a worktree, remove every
  junction in it first (`cmd /c rmdir <junction>`, which removes only the link), then `git worktree remove` WITHOUT
  `--force`.** `git worktree remove --force` follows junctions and deletes the real folder's contents: on 10 Dec 2026
  it emptied the main `apps/android-spike/tools/build` (phone dumps, label_set, app_bench). The phone, Kaggle and `ml/data` stay
  shared: the "one session at a time" rule below still applies.
- In a shared checkout, commit only your own files (another session may have uncommitted edits there).
- **Commit (user, 7 Dec 2026): commit at your own discretion, without asking** (finished, tested pieces of work,
  doc updates; only your own files). **Push only when asked.**

## Parallel sessions (the user talks in one session while another works)
- **Never block the conversation on a wait.** Kaggle kernels, dataset processing, labeling, training,
  long builds and phone benchmarks run in the background (`run_in_background` + a `Monitor` watchdog
  with a heartbeat), so the session stays free to talk and wakes up when the job ends.
- **One session at a time owns the phone and Kaggle.** Only the session doing device or Kaggle work
  runs `adb`, phone scripts (e.g. `tools/bench_phone.sh`) or Kaggle pushes/cancels. Any other open
  session is for conversation, analysis and code only: it reads results and logs, and if it needs the
  phone or a GPU run, it says so to the user instead of touching them. When unsure whether another
  session is using them, ask the user first.

## Current state and next steps (4 Dec 2026)
- `apps/android-spike` runs on the user's Redmi 13 (Android 14, HyperOS). Installed: classifier v1
  (4 outputs). The built APK (`assembleSpikeDebug`, 4 Dec) carries student **v3** + its thresholds; not yet
  installed (the phone left). v1 backup: `ml/out/modesty_320_v1_backup.*`. Touch the phone only when the user asks.
- Pipeline: our classifier (`Modesty.kt`, FP16 weights since 7 Dec) on every photo region (up to
  `MAX_CLASSIFY`=12 inferences within 800ms; leftovers are covered unclassified; `ScoreCache` reuses scores of
  photos seen before a short scroll; no corner sub-tiles since 6 Dec (they added false covers); thresholds from
  `ModestyThresholds` / `assets/modesty_320.json`). Phone test 4 Dec: classify median 233 ms, p90 674 ms per scan.
  Thresholds by severity (5 Dec, guide section 7; `calibrate.py` RECALL): v3 level-4 recall on the phone 94% -> 99.3%.
  Modesty levels 0-4 (0 off, 1 nudity, 2 revealing/swimwear, 3 also short sleeves/above knee/neckline below the collarbones, 4 every woman)
  + "block men" toggle. Level definitions: `docs/labeling-guide.md` (v5: 1/10 size bar for women/nudity, implied nudity, girls 12+, drawings; `ml/levels.py`).
  Guide v4 (4 Dec): per-zone outputs (`levels.ZONES`, `OUTPUTS=zones`), L2 recall reported as strong /
  shoulders-only / cut-off (spec 2.3.4), test labels were 2 Haiku votes + Opus on disputes (`ml/phone_label_merge.py`; historical, Claude no longer labels since 7 Dec).
- **Classifier** ([docs/ml-modesty-plan.md](docs/ml-modesty-plan.md)): MobileNetV3 at 320px letterbox,
  5 sigmoids `t_woman, t_casual, t_reveal, t_manpart, t_nude` (`ml/dataset.py` TARGETS also has `t_strong`,
  not trained yet). Whole region classified and covered, no detector. Small: 30-56ms/region on the phone.
- **Training runs, sizes, data and scores: `ml/RUNS.md` (the ledger; read it before planning a run).**
  4 Dec in short: teacher ft2 (zoom + phone-layout crops) reaches 13% annoying covers at 95% L2 recall on
  real phone regions; Small students stay near 29-32%; the Large student (v4l) is clearly better on dev.
  Running: labels for ~190k images (`modesty-ft-label`), then student v5l (Large) auto-pushes (`ml/out/kaggle/chain5.log`).
- **Phone test set:** `ml/phone_label_set.py` + `ml/phone_label_eval.py` (290 regions, labeled earlier by Haiku agents). Grow it with Gemini labels via Antigravity (7 Dec), not Claude labels.
  **10 Dec 2026: `tools/build` was wiped and partly recovered from Claude/Antigravity history** (`tools/build/RECOVERY.md`):
  all label_set/label_set_r3 crops are back but only 188 of 509 regions have labels (321 wait for Gemini:
  `ml/out/gemini_relabel_phone/TASK.md`, then `ml/phone_label_merge_gemini.py`). Cell-map labels are back
  (`app_bench/cells*/labels.jsonl`, 596 screens) but the clean screens are lost (only grid-drawn copies):
  no cell-map retraining on real screens until they are recollected. Raw phone dumps (`phone_test`) are lost.
- **User priorities:** recall first (a missed revealing/nude photo is unacceptable; extra covers are OK;
  confusing level 2 with 3 is OK). A nude photo must never be visible (cover before classify). A grid of
  9 thumbnails must be classified in < 1 s on the Redmi 13. App thresholds: `assets/modesty_320.json` (`ModestyThresholds.kt`).
- **Paid-launch targets:** spec 2.3.4 (L1 nudity recall >= 99% with <= 10% false covers; L2 recall >= 97% with
  <= 10% annoying covers). Main open problem: false covers at ~98% recall. Results so far: `ml/RESULTS.md`.
- **Next ML steps:** the ordered list is at the bottom of `ml/RUNS.md`. Older notes:
  1. (v4 trained 4 Dec WITHOUT it; open) 6th output `t_strong` (swimwear/underwear, belly, cleavage, upper thigh; level 2 except
     "bare shoulders only"), labels from existing Gemini v2 attributes (plan section 4); VLM labels on the
     ~12k hard images (`ml/kaggle_vlm_label`, <= 100 GPU-min per T4). Teacher: fine-tuned SigLIP (`ml/kaggle_ft`)
     beats linear heads; score = max(whole region, 4 corner tiles) for large regions.
  2. Data gaps (3 Dec, in progress). Done: `active5` = 1,500 Flash-Lite labels on swimwear/lingerie/shirtless
     images (`pick_active.py nude_neg`, labels applied in place via `map.json` / `dataset.ACTIVE_DIRS`):
     bikini false covers at 98% nude recall 54% -> 20% (`ablate_active.py`). `web_test3` (514 agreed crops,
     +134 L2 positives; only 7 men-partial, 0 nude) is in `feed_test`. `nude_test` = 220 nude / 414 hard
     negatives (Commons lists fewer files on reruns: the script now merges labels). `nude_screen_test` (same
     photos in phone layouts, `make_screen_test.py`) + `nude_eval.py`: teacher-tiles nude AUC 0.968 clean vs
     0.90 in layouts (NudeNet 0.89 / 0.75); in layouts, 98% recall costs 68-83% false covers: small nudity
     inside grids is the open L1 problem. `ml/data/openverse` (`fetch_openverse.py`, 2,382 CC photos in gap
     buckets incl. 303 nude-query, Flash-Lite labeled): no measurable change for the base linear heads (all
     metrics inside the CI, `ml/out/ablate_openverse.log`); judge it with the fine-tuned teacher before
     buying more. Final nude report (220 pos): clean teacher-tiles 0.974 [0.960-0.984] vs NudeNet 0.869;
     in layouts 0.880 [0.852-0.907] vs 0.773, weakest = 3x3 grids. Superseded 5 Dec (`ml/region_miss.py`): through PhotoRegions the student is near its
     clean-photo ceiling; the L1 limit is nude-vs-swimwear separation, not region splitting. Gemini
     spent from the $10: ~$5. Second test-label model is now gemini-3.5-flash-lite (user, cost).
     Left: `pick_active.py hard ml/data/active6 1500`; more Commons nudity for training (`fetch_commons.py`,
     backup `ml/out/commons_labels_v2_backup.jsonl`). PhotoRegions is not final and keeps changing (user, 5 Dec):
     never train on its exact crops; train on randomized crops around photos (jittered margins, partial cuts,
     UI around, as `fake_screen`) so the model fits any splitter. Test sets keep full screens + photo boxes;
     PhotoRegions crops are derived by a re-runnable script (`nude_screen_test_hr`).
  3. Per-use-case test slices (spec 4.5.3) before buying more data.
  3b. Review fixes (3 Dec, done, see `ml/RESULTS.md` "Evaluation hygiene"): dev/test split, leak check (no
     inflation), `ml/make_review.py` page ready (the user should label it, ideally someone from the audience
     and a woman). Open: a permissively licensed NSFW model (e.g. GantMan/nsfw_model MIT,
     Falconsai/nsfw_image_detection Apache-2.0; verify the licenses) as an extra TEACHER only, scored on
     nude_test dev in the fast loop before any use; it needs a model download (ask the user first).
  4. On Kaggle (agreed earlier): 50-100k diverse everyday Open Images photos, downloaded inside Kaggle (PC disk
     is tight), pseudo-labeled by the stronger teacher; retrain the student there.
  5. Then: train on full phone-sized screenshots too (and classify the whole screen when PhotoRegions finds no
     region but the screen looks photographic); INT8 + speed; remove NudeNet when recall matches.
- Spike open items (all shared with the `play` flavor): first-enable empty `windows` (fallback in code, not
  verified on the phone); the veil re-appearing on Instagram `reason=content` events (by the code, content
  events no longer raise the veil; SMART mode not re-tested); ~200ms unexplained latency; battery (unmeasured).

## ML (`ml/`, commands in `ml/README.md`)
- Data (~26k public images under `ml/data/`, gitignored): Fashionpedia (human attributes are POSITIVES only,
  absence is not evidence), Open Images, no-people negatives, men, Wikimedia Commons incl. adult nudity
  (`fetch_commons.py`: blocked subcategory words + strict SigLIP child gate, photos only; since 4 Dec the
  assistant MAY view adult nudity to label or debug (developer's decision); anything that may show a minor
  is dropped unviewed), phone-sized screenshots of public sites (`web_shots.py`). **No porn datasets.**
- Real phone data only from a `collector` build on the developer's and a few consenting friends' phones
  (spec 6.2.7): never upload crops the model suspects are nude. Since 11 Dec 2026 (user) a collector report MAY come from
  any scanned app (chats and gallery included; banks etc. are never scanned): only crops the friend chose to report and
  save, and none of them go to Gemini or Kaggle.
- **Test set (never trained on):** `dataset.feed_test()` = feed + feed2 (user's phone dumps, LOCAL ONLY) +
  web_test + every 6th Commons file (`is_holdout`). Labels = two Gemini models agreeing (prompt v2).
- **Labeling (user, 7 Dec 2026): ALL image labeling is done by Gemini only (Flash and Pro). Claude (any model,
  any agent) no longer labels images** and does not write label files by hand; it only writes and runs the
  labeling scripts, merges results and checks agreement. Objective visible-skin answers per
  `docs/labeling-guide.md`, levels derived in `ml/levels.py`. The developer does not label.
  Flash-Lite/Flash for training labels, Pro for disputes and test labels (two models agreeing, prompt v2).
  Phone regions (the user's own screen: feed dumps, `ml/phone_label_set.py`) MAY go to Gemini (user, 7 Dec 2026:
  does not mind his screen being sent). Still: never other people's chats, and never collector data from friends.
- **Gemini tool = Google Antigravity (user, 7 Dec 2026).** The user labels with Gemini through his Antigravity
  subscription, not a pay-per-token API key. It is a subscription he is not otherwise using, so batches can be much
  bigger than ~1,500 (no per-image cost; mind the plan's rate limits). **Workflow (user, 7 Dec 2026):** Claude
  prepares (a) a folder of images and (b) a task `.md` file written fresh for every batch (instructions, the label
  schema from `docs/labeling-guide.md`, the exact output file name and jsonl format, which images to cover). The user
  only tells Antigravity's Gemini "look at that .md". Gemini writes the labels file; Claude then merges and checks
  them with scripts. Write the task `.md` so it is self-contained (Gemini has no other context), and keep each
  batch folder under `ml/out/` or `tools/build/` (gitignored), never in git.
  Fast-loop check after each batch; stop a source when it stops helping. **Never generate images with Gemini.**
  Gemini may refuse nude images: nudity labels come from Commons categories. Don't spend on more plain web crops.
- **Kaggle (free T4):** user `nitayke`; token in `~/.kaggle/access_token` (never print it). Second account
  `shvushon2` (the user's wife's, given 10 Dec 2026 for spare GPU hours): token in `~/.kaggle/access_token_2`, used per command with
  `KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token_2)" ml/.venv/Scripts/kaggle ...` (never print it). It cannot read
  `nitayke`'s private datasets until they are shared with it (web UI) or re-uploaded under it. **Not usable for runs
  (10 Dec 2026): the account is not phone-verified and verification failed, so its kernels have no internet and no GPU.**
  It holds private copies of `modesty-v8-state` (labels only) and `modesty-zone-labels`; nothing else. Dataset
  `nitayke/modesty-train-data` = `ml/kaggle_pack.py` output (public training data + the whole test set; feed
  crops allowed there as TEST only; raw dumps under `apps/.../tools/build` never leave the PC). Student job
  `nitayke/modesty-student-train` (`ml/kaggle_kernel/`, `kaggle kernels push -p .`; results:
  `kaggle kernels output nitayke/modesty-student-train -p ml/out/kaggle_out`). Free GPU is ~30 h/week: download
  data in a CPU-only session, run a big teacher ONCE on GPU and save its embeddings/soft labels as a Kaggle
  dataset, reuse them for every student run. Compare models with
  `ml/eval_report.py` or `ml/vlm_eval.py` (paired).

**ML process rules (learned the hard way). Follow them before any training run.**
- **Decide on dev, report on test.** `EVAL_PART=dev` (default) for checkpoints, thresholds and ablations;
  `EVAL_PART=test` only for the final report before a big decision. Never pick anything on test.
- **Never train a student to find out whether a data or label change helps.** The student almost never
  beats its teacher. First run the fast loop on the PC (`ml/ablate.py`, `ml/teacher_heads.py`). Train a
  student only when the teacher improves beyond the 95% bootstrap interval (`exp0_eval.auc_ci`).
- **Every number gets a confidence interval.** With ~115 level-2 positives, AUC moves +-0.02-0.03 by chance.
- **Error analysis before data collection.** Break results down per category/group (bikini vs nude,
  sleeveless vs t-shirt, men); aggregate AUC hides failures.
- **Small test sets lie.** 37 nude positives said we matched NudeNet; 169 + hard negatives said 0.71 vs 0.91.
- **A bigger teacher is not automatically better.** so400m heads lost to SigLIP-base because 7.5k "no person"
  negatives turned them into person detectors. Cap the weight of no-person negatives; compare on the same rows.
- **The bottleneck is trusted labels, not model size.** Cheap Gemini labels on hard cases are the best ROI.
- **Kaggle:** at most 2 GPU sessions at once (a queued kernel holds a slot); P100 is retired (use T4); cancel
  stuck runs in the web UI. `datasets status` says "ready" for the OLD version while a new one processes:
  wait for the new lastUpdated in `datasets list --mine` and check row counts in the kernel log.
  Then wait ~15 min more: a kernel started 3 min after lastUpdated changed crashed on a missing test image
  (files still unpacking). A QUEUED kernel can stay stuck for hours while new pushes start at once: ask the
  user to Stop Session (reCAPTCHA; the CLI has no cancel), then push under a new slug.
  A dataset version with ~33k loose files (`--dir-mode zip`) was only partly unpacked (half the files
  missing, upload reported success): images now ship as tar shards (`kaggle_pack.py`), and every kernel
  calls `kaggle_data.materialize()`, which unpacks them and fails fast if any test image is missing.
  **Kaggle auto-extracts uploaded `.tar` files** back into loose files (a 1.6 GB tar version sat in
  processing for 9 h, 3-4 Dec): shards are named `img_XX.shard`; the dataset is now `modesty-train-bin`
  (+ `modesty-phone-synth`, `modesty-ft1-weights`). A new private dataset of .shard files was ready in ~5 min.
  Always run a watchdog (Monitor) on dataset/kernel status with a heartbeat; never assume a push happened.
- The Qwen2.5-VL KV-cache shortcut in `ml/kaggle_vlm_label` fails (attention-mask size mismatch) and falls
  back to ~4 s/image per T4: 100 GPU-min gave ~2.9k labels. Gemini Batch is cheaper per useful label.
- **Teacher labeling on Kaggle CPU** (4 cores, `ml/kaggle_label_cpu_bench`, 10 Dec 2026): one fine-tuned SigLIP-base teacher,
  fp32, whole image = ~3 img/s (~9 h per 100k); whole + 4 corner tiles = 0.57 img/s (~49 h per 100k per teacher).
  Dynamic INT8 (`quantize_dynamic` on Linear) is only 1.3x faster and wrecks the scores (p99 abs diff 0.37): never use it for labels.
- **Open Images human-verified labels are used up for skin photos** (fetch3, 10 Dec 2026): after fetch1 + fetch2, 0 new
  people photos with swimwear/beach/fitness labels and 195 close-ups remained (31k dressed women, 42k men left). More
  swimwear needs another source (e.g. OI machine-generated labels). Kaggle runs at most 5 batch CPU sessions per account at once ("Maximum batch CPU session count of 5" on push).
- **Open Images machine labels find skin photos, but most are not hosted** (fetch4, 10 Dec 2026): 38k picks (18k
  swimwear, 20k summer/fitness), 75% returned HTTP 404 from the S3 image host (all errors were 404, retries change
  nothing); 9.4k downloaded. Random machine-labeled ids 404 only ~15%. Open Images is about used up for swimwear.

## Repository layout
```
docs/spec.md            product spec, roadmap, KPIs, open questions (keep it updated)
docs/ml-modesty-plan.md decided plan for the modesty classifier
docs/play/              Play drafts and the user's checklist
docs/archive/           original exported spec, do not edit
apps/android-spike/     technical spike, plain Views (files and setup: its README)
ml/                     classifier pipeline (ml/README.md, results in ml/RESULTS.md)
# planned: apps/android/ (real app, Compose), apps/web/ (dashboard), supabase/
```

## android-spike
One AccessibilityService: motion, then drop rects and maybe show a veil, then debounce, capture,
photo regions, classifier, covers. Every stage is timed into `Metrics`.
File roles, converter setup and install steps: `apps/android-spike/README.md`.

Build (no system JDK; use the local Temurin 17):
```bash
export JAVA_HOME="/c/Users/user/.jdks/jdk-17.0.21.1+2"
cd apps/android-spike && ./gradlew assembleSpikeDebug     # internal spike (debug tools)
./gradlew assemblePlayDebug bundlePlayRelease             # Play closed-testing build
```
Flavors (spec 8.4.4): `spike` (`app.filterspike`, dumps, no consent gate) and `play`
(`app.imagefilter`, permanent Play id, consent gate, no permissions at all), plus `collector`
(`app.imagefilter.collector`, sideloaded APK for consenting friends, spec 6.2.7: image error reports
saved on the phone and shared as a ZIP, still no INTERNET; its code lives only in `src/collector`, the
others compile the no-op `src/noCollector/FlavorHooks.kt`; ingest with `ml/collector_ingest.py`). Release
signing reads `keystore.properties` (gitignored). UI text lives only in `res/values/strings.xml`.
The model asset `modesty_320.tflite` is gitignored; build it with `ml/export_tflite.py`.

Emulator: AVD `spike36` (`emulator -avd spike36 -no-snapshot -no-boot-anim -gpu swiftshader_indirect`).
Enable the service: `adb shell settings put secure enabled_accessibility_services app.filterspike/app.filterspike.FilterService`.
Logs: `adb logcat -s FilterSpike`. Don't accept Chrome's first-run terms. Real timings only come from a phone.

Phone (wireless adb): the connect port (and IP) change when developer options change; find it with
`adb mdns services`, then `adb connect`. If the port refuses, ask the user for IP:port and a pairing code
(`adb pair`). HyperOS also needs "Install via USB" and "USB debugging (Security settings)". Installing an
update can leave our accessibility service disabled. The first enable after an install often left `windows` empty
(no app window, nothing scanned until toggled again). Re-setting `serviceInfo` (6 Dec 2026) did NOT fix it: still 3 of 3
installs on 6 Dec (open bug). A fallback (window id from `rootInActiveWindow` / the current app's events, else
display capture for 30 s) is in `FilterService.startScan` but not yet verified on the phone. Until it is, phone
test scripts must toggle the service off and on after installing.
`PhotoRegions.find` costs ~4 ms on the PC JVM but ~40 ms (p90 ~90) on the phone (logged as `regions:`).
`Bitmap.getPixels` is slow on the phone (per-pixel conversion, 15-45 ms per scan): read once with
`copyPixelsToBuffer` (bytes R,G,B,A). The first find after start costs ~500 ms (cold JIT): warmed up at start.

## Hard-won facts (don't rediscover these)
- onnx2tf downloads a pickled calibration `.npy` unless one exists in its cwd (`export_tflite.py` writes one):
  never enable `allow_pickle`.
- All overlays must be `TYPE_ACCESSIBILITY_OVERLAY` (touches pass through even when opaque).
  `TYPE_APPLICATION_OVERLAY` above 80% opacity blocks touches on Android 12+.
- `takeScreenshotOfWindow` (API 34+) excludes our overlays, so the veil can stay up during capture.
  `takeScreenshot` includes them: on API 30-33 the veil comes down first, and a display capture may add
  rects but never remove them (spec 3.3.8). `adb screencap` also includes our overlays.
- **Redmi 13 performance:** GPU delegate fastest (NudeNet 92ms). XNNPACK in LiteRT 1.0.1 ignores
  `setNumThreads`, but it is still the classifier's CPU fallback (since 5 Dec): plain CPU kernels are ~4-6x
  slower (~100 ms vs 16-27 ms, Small 320). FP32 is no faster than FP16.
- **onnx2tf turns torch's Hardsigmoid (MobileNetV3) into `RELU_0_TO_1`, which the GPU delegate does not run**
  (18 of 118 ops on the GPU, 35 ms vs 11 ms per region). `export_tflite.py` rewrites the activations with ReLU6
  and fails if `RELU_0_TO_1` remains. Check any new model with `tools/bench_phone.sh` ("Replacing N out of N").
- Fill model input from a `FloatArray` with one bulk put (6ms), never per-element `FloatBuffer.put` (170ms).
- Classifier speed (6 Dec 2026): the invoke is the cost (Large ~32 ms on the GPU), input prep only ~6 ms per region.
  `Modesty` runs a batch-4 interpreter on the GPU (`resizeInput` on the b1 model, 22 ms per image) and caches the
  GPU kernels in `codeCacheDir` (`setSerializationParams`: start 1.8 s -> 0.3 s). One GpuDelegate per interpreter.
- **Object size in the model input is what matters.** Crop to the photo before blaming the model
  (`tools/tiling_experiment.py`).
- Debug model inputs: `adb shell touch /storage/emulated/0/Android/data/app.filterspike/files/dump_next`,
  scroll once, pull `files/dump/`. FP/FN review: `tools/sample_feed.sh` + `tools/annotate_dump.py`. Dumps are
  the user's screen: keep them under `tools/build/` (gitignored). Replay rule changes on `scan.json` in Python
  before porting to Kotlin.
- **PhotoRegions has one implementation: `PhotoRegions.kt`** (since 6 Dec 2026). PC scripts call
  `tools/photo_regions.py` `find_regions(img, content)`, which compiles that file for the JVM (stand-ins in
  `tools/regions_jvm/`, classes cached by source hash) and keeps one JVM server running. Change only the Kotlin;
  `tools/test_photo_regions.py` (and `--bench`) test it directly. Do not write a Python copy again.
- Scroll events (spec 3.3.10): Chrome reports each scroll twice (FrameLayout with pixel deltas + WebView
  with scrollY in other units): lock onto one source per gesture. WhatsApp's chat is an old ListView
  (delta 0,0, item indices only): `ListScrollProbe` measures item edges; the first child's top is clipped
  to the list's top, so use unclipped edges. Facebook's RecyclerView reports deltas. WhatsApp's doodle
  wallpaper is detected as photo regions (wasted inferences).
- **YouTube sends no scroll events without `flagIncludeNotImportantViews`** (its feed RecyclerView is not important for
  accessibility): covers stood still and jumped at the next scan (phone, 7 Dec 2026). Check `uiautomator events` vs our
  `scroll` log lines when covers lag in an app.
- Toggling the service off/on via `settings put` in quick succession can leave the process with NO overlay windows while
  scans keep running (`ScanRecord rects=N`, nothing on screen, none of our windows in `dumpsys window windows`).
  Test scripts: `am force-stop app.filterspike` between off and on (open bug, 7 Dec 2026).
- Accessibility-tree walks are IPC (over 1 s in Chrome): never on the scan path (`treeWorker`, 40ms budget).
- **litert-gpu-api 1.0.1 has no targetSdk in its manifest**, so the merger adds `READ_PHONE_STATE` and storage
  permissions; the main manifest strips them. Check `merged_manifest/playRelease` after any dependency
  change (Data safety "No data collected" relies on zero permissions).
- LiteRT 1.0.1 x86_64 `.so` files are 4 KB aligned (Play rejects): release builds ship ARM ABIs only.
- HyperOS ignores `ACTION_ACCESSIBILITY_DETAILS_SETTINGS` and opens the general accessibility list.
- Hebrew string resources: real newlines collapse, use `\n`; Latin text inside RTL needs `BidiFormatter.unicodeWrap`.
- AGP downloads a missing SDK platform by itself when the license file exists.
- NudeNet does not measure modesty (deep-V dress breast_covered 0.24, plain T-shirt 0.37): no thresholds fix that.
- Phone feeds (user, 5 Dec 2026): the assistant MAY open and screenshot the user's own YouTube feed
  (incl. Shorts) for testing. TikTok (user, 10 Dec 2026): the assistant MAY open TikTok on the phone,
  scroll the For You feed and search, and screenshot them for testing, whenever it needs to (read and
  scroll only, as below; for training data prefer searched content, the For You feed is unrepresentative). WhatsApp and Facebook (user, 5 Dec 2026): the assistant MAY open them on
  the phone, scroll the chat list, chats and the feed, and screenshot them for testing, whenever it
  needs to. Read and scroll only: never type, send, react, call or change anything there, and never
  copy chat content into the repo or docs. Other personal apps: still off limits; prefer public pages.
- ML on this PC: no CUDA; SigLIP-base embeds ~5 img/s; use Kaggle for heavy work. Disk is tight (~20GB):
  store images at max side 512, delete archives after extraction.
- Kaggle CLI 2.x on Windows: run `datasets create` from inside the folder with `-p .`; needs `six`.
- transformers 5: image/text features return an object, use `.pooler_output`; SigLIP text needs
  `padding="max_length"`.
- Python `open(p, "w")` on Windows writes CRLF; pass `newline="\n"` for repo files.
- Gemini: Flash ~$0.0017/image, Flash-Lite ~$0.0008/image. Two models disagree ~2% with the visible-skin prompt v2
  (6% on feed/web crops: 64 of 1,086, dropped from the test unless a human label exists).
- A 64-bit dHash is useless for train/test leak checks: plain-background studio photos collide (1,192 false
  "copies"). `ml/test_leak.py` confirms with a 256-bit dHash + 8x8 colour.
- Texture alone misses smooth skin close-ups (no region at all): PhotoRegions "soft colour cells" fix it. Soft cells
  must not count for XY-cut pieces, or a smooth photo shreds into dozens of regions. Flat illustrations remain a gap.
- **Never build a set (or reload a JSON) inside a list comprehension over ~190k rows** (`[r for r in keep if r['path'] not in set(json.load(...)['drop'])]`):
  the v8 stage 2 froze before `train args:` and burned 12 GPU hours with 0 epochs. Hoist it out of the loop (`kaggle_v8_all/run.py`).
  Check for `train args:` and the first epoch line within ~20 min of any kernel start.
- **Kaggle kernel chains:** a cancelled kernel is "not a valid kernel source"; pass big intermediate files (labels, embeddings, `last.pt`)
  through a private dataset instead (`nitayke/modesty-v8-state`). Weekly GPU quota is 30 h (28.6 h were used on 7 Dec); with a nearly empty
  quota a kernel waited ~10 h in QUEUED. The reset time is unverified. `ml/kaggle_v8_resume/make_resume.py` (resume kernel, `--init last.pt`
  is a warm restart: optimizer, EMA and LR schedule restart) and `orchestrator.py` (watchdog that pushes a resume after a 9 h end) exist;
  the orchestrator's resume path was never tested end to end (v8 finished in one run).
- App cover thresholds live next to the model (`assets/modesty_320.json`, `calibrate.py --write`), not in code.

## Product rules that code must respect
- **Localization / i18n (strict rule):** Never hardcode Hebrew (or any user-facing UI text) in Kotlin
  code or XML layouts. Every user-facing string MUST live exclusively in `res/values/strings.xml`
  (referenced via `R.string.*` / `@string/*`), so adding English, Arabic, or any other language is
  strictly a `res/values-xx/strings.xml` folder. (Internal `spike`-only debug panels are the sole
  exception, not user-facing screens.)
- **Privacy:** user/beta builds never upload images (or embeddings). Upload code exists only in a separate
  `collector` flavor, never compiled into others (spec 6.2.2, 6.2.7).
- No overlay at all in banking, payment, HMO and government apps (spec 3.2.4).
- No veil by default (user, 5 Dec 2026): covers ride along with scroll deltas (`ScrollTracker`) and the
  screen is rescanned while scrolling slowly; new photos are covered after classification. Untracked
  motion (window change, no scroll distance, API < 34) still drops the covers (spec 3.3.10).
- A photo that was not classified stays covered once a scan has seen it (spec 4.5.1).
- No on-device online learning; thresholds change only through reviewed batches (spec 3.3.9).
- Self-control (1.0) never fights the user; hermetic lock-down is 2.0 only (spec 1.2.3).

## Keeping docs current
- When a decision changes or something is verified on a device, update `docs/spec.md` in the same
  commit (the section, the KPI table 2.3.1, open questions 8).
- New measured ML results go to `ml/RESULTS.md`, not here. Non-obvious build or tooling facts go under
  "Hard-won facts" above.
