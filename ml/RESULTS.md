# ml/ results log

Measured results, moved out of CLAUDE.md (3 Dec 2026) so they are not loaded into every session.
Newest at the bottom. Every AUC on a test set of a few hundred rows moves +-0.02-0.03 by chance:
compare with the bootstrap CI, not the point value. Running notes: `ml/out/progress.md` (gitignored).

## Students and teachers (before 3 Dec 2026 evening)
- Teacher v2 (SigLIP-base heads) test AUC: reveal 0.923, casual 0.905, nude 0.978, manpart 0.972.
- Student v1 (4 outputs, installed on the phone): reveal 0.914 on 274 regions. At the app thresholds:
  level 2 recall 98% with 36% false covers.
- Student v2 (5 outputs): trained on CPU (`ml/out/train_v2.log`, `ml/out/student_v2/`) and on Kaggle (version 1).

## Fast loop (`ml/ablate.py`, SigLIP-base heads, 630 test rows incl. web_test2 + nudity test)
- Old data: reveal 0.905 / casual 0.879 / nude_test 0.920.
- All new data: reveal 0.957 [0.93-0.97] / casual 0.957 / woman 0.966 / nude_test 0.942 (NudeNet 0.907 on the
  same nudity test).
- Biggest single gain: Gemini labels on screenshot-like web crops (`web_train2`, +0.036 reveal, +0.058 casual).
  Commons nudity: +0.022 on nude_test.
- web_train3 (773 more Gemini-labeled web crops) moved the base teacher only inside the CI: web crops are
  saturated for SigLIP-base heads. Don't buy more until the teacher changes.

## Paid-launch targets (spec 2.3.4) vs. the base teacher
- Base teacher: L2 annoying covers 41% at 98% recall on whole regions.

## Sub-tiles
- ~40% of hard L2 misses were regions mixing several photos and text (the woman fills a small part of the input).
- Score = max(whole region, 4 corner tiles 60%x60%): L2 AUC 0.954 -> 0.974 (paired gain 0.02 [0.008-0.033]),
  annoying covers at 98% recall 41% -> 23%. Tile only large regions (latency). Embeddings: `ml/out/emb_test_tiles.npz`.

## Fine-tuning (`ml/kaggle_ft`, SigLIP-base end to end, 5 epochs, 25 min T4)
- L2 AUC 0.954 -> 0.977 whole / 0.982 with tiles (paired gain +0.027 [+0.010, +0.042]).
- Annoying covers at 95% recall 8%, at 98% 17%.
- Compare candidates with `ml/vlm_eval.py` (paired, same 995 rows). so400m fine-tune: `ml/kaggle_ft_large`.
  VLM yes/no-logit probe: `ml/kaggle_vlm`.

## Label cleaning (`ml/label_clean.py`, out-of-fold disagreement)
- ~2% suspicious; dropping them changed nothing. Label noise is not the bottleneck.

## Data-gap work (3 Dec 2026 evening)
- Error analysis of the fine-tuned teacher: every nudity positive (train and test) was a clean Commons photo;
  at 98% nude recall it covered 46% of bikinis.
- `ml/pick_active.py nude_neg` + 1,500 Flash-Lite labels in `ml/data/active5` (~$1.2):
  `ml/ablate_active.py ml/data/active5`: nude AUC 0.949 -> 0.960, bikini false covers at 98% recall 54% -> 20%,
  L2 annoying covers at 95% 33% -> 23%, men AUC 0.973 -> 0.951 (10 positives, inside CI).

## Evaluation hygiene (3 Dec 2026, review)
- Until now `best.pt` (train_student), the app thresholds (calibrate) and every ablation were chosen on the
  same rows they were reported on. From now on: `dataset.part_of` splits each evaluation set by group (phone
  screen / web page / Commons photo series) into dev (decisions) and a locked test (final reports). Split:
  feed_test 579 dev / 565 test (L2 positives 191 / 121, nude 37 / 34), nude_test 321 / 313 (nude 108 / 112).
  Numbers above this section are on both parts together.
- Leak check (`ml/test_leak.py`): 99 training rows copy a test photo or share its Commons photo series
  (65 series, 16 Commons near-copies, 18 others). A 64-bit dHash alone was useless here: it "matched" 1,192
  rows, mostly plain-background studio photos (one test image to 180 Fashionpedia photos); near-copy now also
  needs a 256-bit dHash and an 8x8 colour match.
- Did the leak inflate results? `EVAL_PART=all ml/ablate.py leaked` (base teacher heads): without the leaked
  rows every AUC is within 0.001 (nude_test 0.969 vs 0.968, L1 fp@98 16% vs 15%, L2 fp@98 43% vs 46%), all
  inside the CI. No: the earlier numbers were not inflated by leaks. `build()` now drops those rows anyway.
- Gemini test labels: 64 of 1,086 feed/web rows (6%) are disagreements and were silently dropped from the test.
  `ml/make_review.py` builds a local page with them plus 240 random agreed rows for a human labeler.

## Phone test (4 Dec 2026, Redmi 13, spike build with student v1)
TikTok For You, Facebook feed and Instagram Explore in Chrome; 130 photo regions dumped (`dump_next`),
kept on the PC (`apps/android-spike/tools/build/phone_test`), re-scored with `ml/phone_eval.py`.
- Speed: classify median 233 ms per scan, p90 674 ms, max 1112 ms (first scans, cold).
- Share of regions covered with the app thresholds (v1 = what the phone ran):

  | app (regions) | v1 L2 | v2 L2 | ft1 teacher L2 | ft1 L4 |
  |---|---|---|---|---|
  | TikTok (19) | 63% | 79% | 26% | 58% |
  | Facebook (42) | 62% | 69% | 40% | 60% |
  | Instagram Explore (69) | 78% | 75% | 64% | 91% |
- v1 and v2 cover almost everything with a person, so the levels hardly differ. Their false covers: men
  (bearded faces, suits, T-shirts), hands grating cheese (r 1.00), a baby (0.56-0.86), a drag-queen face
  close-up, a woman in sweater and jeans. The fine-tuned teacher gets almost all of these right.
- Teacher failures (data to add): tight face/lip/eye close-ups of women -> reveal 0.99-1.00 (most of
  Explore); men in tank tops or T-shirts up to 0.97; a shirtless man -> nude 0.98 (an L1 false cover).
- Fixes started: deep-zoom crops in the teacher (`ml/kaggle_ft` ZOOM_P: crops of a photo keep its 0
  labels, its 1 labels become unknown); phone-layout crops (`ml/phone_synth.py`: real app screens as
  templates, public labeled photos pasted into their photo regions, app UI kept on top). Templates for
  training come only from the second round of dumps (`*2`); the first round stays the phone test.

## Teacher ft2 and student v3 (4 Dec 2026 early morning)
- ft2 = ft1 recipe + deep-zoom crops (ZOOM_P 0.25) + 4,000 phone-layout crops (`ml/phone_synth.py`,
  templates from the second dump round only). Paired on 494 dev rows (tiles): L2 AUC 0.984 vs ft1 0.980,
  annoying@95 6% vs 7%, @98 18% vs 14% (all inside noise). nude_test (365 rows): AUC 0.911 vs 0.927,
  paired diff -0.017 [-0.039, +0.006]; the mean of ft1 and ft2 gives 0.929. Hence the labels for student
  v4: nudity = mean(ft1, ft2), every other output = ft2 (`ml/kaggle_label`).
- On the hand-checked phone regions (first dump round, never templates) ft2 removes almost every false
  cover ft1 still had: man in striped tee 0.73 -> 0.03, shirtless man nude 0.98 -> 0.15, men in tank tops
  0.94 -> 0.50, modest woman outdoors 0.85 -> 0.48; every true L2 case stays 0.94-1.00. Regions with L2
  score >= 0.5: TikTok 21% -> 16%, Facebook 38% -> 12%, Instagram Explore 62% -> 48%.
  (Most high Instagram scores are bare shoulders / tank tops / short skirts, i.e. correct L2.)
- Student v3 (ft1 soft labels on 84k rows, 14 epochs, 87 min T4), `ml/eval_report.py` on 579 dev rows vs v2:
  L1 AUC 0.978 vs 0.880 (fp@98 19% vs 81%), L2 AUC 0.925 vs 0.891 (fp@95 44% vs 51%), men 0.914 vs 0.849.
  Phone regions with L2 >= 0.5: TikTok 53% -> 26%, Facebook 55% -> 33%, Instagram 71% -> 65%. Still
  wrong: hands (0.99, nude 0.53), shirtless man (nude 0.93), modest woman outdoors (0.99).
- App thresholds for v3 (`modesty_320.json`): 95% dev recall for levels 2-4 (t_reveal 0.392), nudity at
  98% (0.288). At 98% L2 recall t_reveal would be 0.103 and cover ~70% of non-revealing dev rows.

## Phone test set v1 (4 Dec 2026): 290 real phone regions, agent labels
`ml/phone_label_set.py` cut 299 de-duplicated photo regions from all phone dumps (TikTok, Facebook,
Instagram web; stays on the PC). Labels: 3 Haiku 5.5 agents answering `docs/labeling-guide.md`, levels
from `ml/levels.py`. Check against Claude's own labels on 60 regions: field agreement 92-100%; every
region Claude marked L2 Haiku also marked L2 (+2 more: a swimsuit Claude skipped as a possible minor, a
shoulder at the frame edge); most level disagreements were UI crops marked "unreadable" (now defined
in the guide). 290 usable regions: 48 L2, 50 L3, 108 with a woman, 0 nude.
`ml/phone_label_eval.py`, app thresholds of v3 (`modesty_320.json`) for every model:

| model | L2 AUC | L2 recall | annoying covers (no woman / modest woman) | L3 covers on no-woman | nude score over thr on non-nude |
|---|---|---|---|---|---|
| v2 | 0.890 | 100% | 68% | 59% | 10% |
| v3 (on the phone build) | 0.932 | 100% | 45% | 34% | 17% |
| ft1 teacher | 0.942 | 96% | 35% | 31% | 4% |
| ft2 teacher | 0.960 | 96% | 16% | 8% | 3% |

Reading: the ft2 teacher is close to the paid target on real phone content; the student is the gap
(45% annoying covers, and 17% of non-nude regions over the nude threshold = level-1 false covers).
48 positives: every recall number is +-5-7 points; collect more phone regions before final decisions.

## Phone test set v2 labels (4 Dec 2026): guide v4, 2 Haiku votes + Opus on disputes
Same 299 regions, relabeled under `docs/labeling-guide.md` v4 (`ml/phone_label_merge.py`): two independent
Haiku 5.5 votes, Opus 5.5 decides each disputed field (83 of 299 regions had a dispute). Narrowed
`unreadable`: all 299 regions are now usable (v1 dropped 9 and treated UI "unreadable" as negative).
- **Agreement where a vote said true** (overall agreement hides this): shoulder 89%, belly 90%, swimwear 78%,
  knee 78%, upper arm 68%, chest below collarbone 67%, upper thigh 57%, breast 50%, unreadable 53%, cut_off 70%.
  A single Haiku pass is not a test label at the fine boundaries.
- **49 L2 positives: 23 strong, 26 shoulders only; 34 of the 49 are cut off by the region edge.** Most phone
  L2 photos are partly off-screen while scrolling: the cut-off slice is the main one, not an edge case.
- App thresholds of v3 (`modesty_320.json`) for every model:

| model | L2 AUC | L2 recall: strong / shoulders / cut off | annoying covers | L3 covers on no-woman | nude>thr on non-nude |
|---|---|---|---|---|---|
| v3 (phone build) | 0.939 | 23/23, 26/26, 34/34 | 44% | 31% | 17% |
| v4l (Large) | 0.950 | 22/23, 26/26, 33/34 | 22% | 15% | 8% |
| ft2 teacher | 0.979 | 22/23, 26/26, 33/34 | 13% | 8% | 3% |

- The one strong miss (v4l and ft2): `tiktok2_s16_0238`, a crystal bodice over sheer mesh (skin through sheer
  fabric). v4l scores 0.24 for t_reveal there. Sheer fabric is a data gap.
- v4l at v3's thresholds halves the annoying covers (44% -> 22%) at 98% recall. 23 strong positives: every
  recall number here is +-7-10 points; grow the set.

## Student v4 (4 Dec 2026, ft2 labels + phone-layout crops, MobileNetV3-Small)
- Dev (579): L2 AUC 0.941 vs v3 0.925, fp@95 38% vs 44%; L1 AUC 0.971 vs 0.978, fp@98 43% vs 19% (37 pos).
- Phone set (290 regions, 48 L2), annoying covers at EQUAL L2 recall:

  | model | recall 90% | recall 95% | recall 100% |
  |---|---|---|---|
  | v3 | 19% | 29% | 34% |
  | v4 | 22% | 32% | 48% |
  | ft2 teacher | 10% | 13% | 63% |
- So v4 is not better than v3 on the phone: a better teacher did not transfer to the small student
  (its lower covers at fixed thresholds were only a calibration shift). The student is the bottleneck.
  The APK keeps v3. Next: MobileNetV3-Large student on the same labels (`modesty-student-v4l`), then the
  100k-image distillation set (plan step 4).
- Note: on the phone set v3 reaches 100% L2 recall at t_reveal 0.51 with 34% annoying covers, vs 45%
  at the dev-calibrated 0.392. Recalibrate on phone data once it has a few hundred positives.

## Student v4l (MobileNetV3-Large, same data/labels as v4; 4 Dec 2026)
- Dev (579): L2 AUC 0.951 (v4 small 0.941, v3 0.925), fp@95 29.5% (38%, 44%), fp@98 42% (53%, 70%);
  men 0.952; L1 AUC 0.983 but fp@98 42% (37 positives: noisy).
- Phone set (290): L2 AUC 0.937 (v3 0.932); at v3's thresholds L2 recall 96%, annoying covers 26%
  (v3 45%), non-nude over the nude threshold 8% (v3 17%).
- Capacity helps (clearly on dev). CPU speed on the PC: large 65 ms vs small 34 ms per 320px image.
- Next: labels for the 88k new Open Images (men / dressed women / close-ups) + 20k phone-layout crops
  (`modesty-ft-label2`; the first push sat QUEUED 40+ min after the GPU freed up), then a large student.

## Phone speed: Small (v3) vs Large (v4l), Redmi 13, GPU delegate, FP32 (4 Dec 2026)
Same session, 20 Instagram Explore (Chrome) + 20 TikTok swipes each; `classify:` lines in logcat
(`tools/build/phone_test/logcat_v3.txt`, `logcat_v4l.txt`). "invoked" counts whole regions; every large
region adds 4 corner tiles, so one TikTok frame = 5 inferences.
- Model time per inference: Small ~30-40 ms, Large 90-100 ms (about 2.5x).
- Classify time per scan: Small median 328 ms, p90 819 ms (9 regions ~ 830 ms, capped by the 800 ms
  budget); Large median 821 ms, p90 896 ms: it hits the budget almost every scan, so regions past it are
  covered unclassified. One full-screen TikTok frame: Small 228 ms, Large 566 ms.
- Verdict: Large on every region does not fit the 1 s grid target. Options: cascade (Small on all, Large
  only on uncertain regions), drop corner tiles for Large, batch inference, INT8 on CPU, 256 px input.

## Phone speed: export fix, batching, CPU vs GPU (5 Dec 2026, `tools/bench_phone.sh`)
TFLite `benchmark_model` (nightly Feb 2025, newer than the app's LiteRT 1.0.1) on the Redmi 13, student v3,
variants from `ml/bench_export.py`, 40 runs each, ms per image. Raw: `apps/android-spike/tools/build/bench/`.
- **The export was the bottleneck.** onnx2tf turns torch's Hardsigmoid into `RELU_0_TO_1`, which the GPU
  delegate does not run: only 18 of 118 ops were on the GPU (3 partitions, ping-pong with the CPU). Rewriting
  hardsigmoid/hardswish with ReLU6 (`export_tflite.relu6_acts`, identical scores) puts 117 of 117 ops on the GPU.

  | 320 px, ms per image | old export | ReLU6 export |
  |---|---|---|
  | GPU, batch 1 | 35.6 | **10.7** |
  | GPU, batch 4 / 9 | 32.1 / 33.3 | 9.1 / **7.9** |
  | CPU XNNPACK 4 threads, batch 1 / 9 | 23.0 / 27.6 | 15.7 / 14.6 |
  | CPU plain kernels 4 threads (the app's fallback) | 95.1 | 103.3 |
  | GPU 224 px, batch 1 | 27.3 | 10.1 |
- Batching on the GPU: about 25% per image (10.7 -> 7.9 at batch 9). GPU + XNNPACK at the same time: 13.8 and
  15.4 ms each, so about 7 ms/image together (as good as batch 9, no fixed batch size needed).
- INT8 (full integer, per-channel): GPU 16.3 ms (slower than FP), XNNPACK fails to prepare, plain CPU 42 ms. Not useful.
- 224 px saves almost nothing on the GPU once the export is fixed (and costs accuracy, see "v6z at a lower input size").
- Large (v6z) variants are exported (`BENCH_WORK=ml/out/bench_large`) but not yet measured on the phone; the
  4 Dec "Large 90-100 ms" was measured with the old export.
- Caveat: newer TFLite than the app and the model alone (no NudeNet on the GPU at the same time); confirm in the
  app's `classify:` logcat lines.

## Phone speed by input size, Large (v6z) vs Small (v3), ReLU6 export (5 Dec 2026 evening)
`BENCH_QUICK=1 tools/bench_phone.sh` (Redmi 13, TFLite benchmark_model, 40 runs, ms per image; raw:
`apps/android-spike/tools/build/bench{,_large}/results.tsv`). 448/512 = the same weights at a larger input.

| ms per image | Small 320 | Small 320 b9 | Small 448 | Small 512 | Large 320 | Large 320 b9 | Large 448 | Large 512 |
|---|---|---|---|---|---|---|---|---|
| GPU | 14.7 | 8.2 | 21.7 | 23.6 | 31.8 | 19.9 | 49.9 | 58.6 |
| CPU XNNPACK 4t | 27.1 | 25.9 | 51.5 | 71.1 | 74.4 | 71.2 | 150.7 | 195.0 |
- With the fixed export, **Large costs ~32 ms on the GPU** (not the 90-100 ms of the old export): a 3x3 grid in one
  batch ~180 ms. Large on every region fits the 1 s target on GPU phones; the cascade matters mainly for CPU-only phones.
- One Large 512 pass (59 ms) is ~2.7x cheaper than whole + 4 corner tiles at 320 (5 x 32 ms); Small 512 is 24 ms.
- CPU-only phones: Small only (Large 74 ms/region, 195 ms at 512). Small 320 GPU was 10.7 ms in the morning run:
  expect +-30% between sessions (heat); compare within one session.
- App change: the classifier's CPU fallback is now XNNPACK (was plain kernels, ~100 ms).

## Phone test set v2 (4 Dec 2026 noon): 507 regions, guide v4 labels
Round 1 (`label_set`, 299 regions, relabeled under guide v4 by the peer session) + round 3
(`label_set_r3`, 210 regions from Instagram Explore + TikTok dumps taken 4 Dec 10:00, 2 Haiku votes + Opus
on the 110 disputed regions; most disputes were `cut_off`, then upper arm / shoulder on strap tops).
`ml/phone_label_eval.py label_set,label_set_r3 ...` (output `ml/out/phone_eval_r1r3.txt`):
507 regions, 114 L2 (57 strong, 57 shoulders only; 80 of the 114 are people cut by the region edge), 0 nude.

| model | L2 AUC | annoying @90% L2 recall | @95% | @100% | non-nude over nude thr |
|---|---|---|---|---|---|
| v3 (Small, in the APK) | 0.920 | 19% | 32% | 91% | 17% |
| v4 (Small) | 0.921 | 21% | 24% | 89% | 8% |
| v4l (Large) | 0.936 | 13% | 24% | 77% | 9% |
| ft2 teacher | 0.968 | 9% | 10% | 54% | 3% |
- With twice the positives the picture holds: ft2 meets the 10% annoying target at 95% recall on real
  phone content; students sit at 24-32%. 100% recall is far off for all (a few hard misses, mostly cut-off
  strong cases), so the paid target "97%" lands between the 95% and 100% columns.

## Nudity (L1) check of students and ft2 (4 Dec 2026 evening, `ml/score_sets.py` + `ml/nude_eval.py`)
`EVAL_PART=all`, 220 nude / 414 hard negatives (bikini, lingerie, shirtless men), clean and in phone layouts.
Scores: students whole image; ft2 = max(whole, 4 tiles); "teacher" rows = the old linear SigLIP-base heads.

| model | clean AUC | layouts AUC | clean: false covers at 98% recall (bikini / lingerie / shirtless) |
|---|---|---|---|
| base linear heads, tiles | 0.973 | 0.875 | 28% / 26% / 24% |
| ft2 (fine-tuned) | 0.940 | 0.823 | 55% / 27% / 30% |
| NudeNet | 0.869 | 0.773 | 81% / 70% / 86% |
| v4l (Large student) | 0.855 | 0.657 | 93% / 55% / 78% |
| v3 (Small student, in the APK) | 0.788 | 0.606 | 91% / 50% / 75% |
- Nudity is the weakest output of the students: below NudeNet on clean photos, far below it in layouts.
  At L1 every model covers most bikinis at 98% recall (recall-first keeps nudity hidden, but L1 users get
  many false covers). The fine-tuned teacher is worse at nudity than the old linear heads (0.940 vs 0.973):
  fine-tuning traded nudity separation for modesty levels. Lever: a nudity-specialised teacher signal
  (e.g. keep the linear-head / ft1 nudity score in the distillation labels), and nude-vs-swimwear
  examples in phone layouts for the student.

## Severity thresholds (5 Dec 2026, phone set v2, 507 regions)
`calibrate.py` per-output dev recall: nude 99.5%, woman 99%, strong 98%, reveal 90% (95% without a usable
t_strong), casual 88%, men 90% (docs/labeling-guide.md section 7). `phone_label_eval.py` now prints level-4
recall and applies `t_strong` when the sidecar has it.
- **v3 (app):** level-4 recall 94.1% -> **99.3%** (271/273); covers on regions with no woman (level 4 only)
  45% -> 68%. Levels 1-3 unchanged (t_reveal stays 0.392).
- **v6z (Large, usable t_strong, dev AUC 0.954):** severity vs flat 95%: L2 recall 95% both, strong 93% (53/57)
  both, annoying 22% vs 20%; level 4 93.8% vs 91.6% (no-woman covers 44% vs 27%). Dev-calibrated thresholds
  do not reach the phone targets: t_woman at 0.2 still misses 17 women on the phone.
- Level-4 misses (v6z): 12 of 17 are cut-off slices of a full-screen video woman (jeans, a hem, hair), 3 blurred
  background faces, 2 label noise. A region-level fix (cover cut-off neighbours of a woman region at level 4)
  fits them better than more data.

## Student v5l (4 Dec 2026): Large, ~185k rows (fetch2 + 20k phone-layout crops), 14 x 60k, 2.4 h T4
- Phone set v2 (507 regions): L2 AUC 0.945 (v4l 0.936); annoying covers at equal L2 recall
  90% 11% (v4l 13%), 95% 19% (24%), **100% 41% (77%)**; at v3's thresholds 24% annoying, 96% recall.
- Dev (579): L2 AUC 0.957 (0.951), fp@95 29% (same), men 0.958; L1 AUC 0.983, fp@98 38%.
- Nudity: clean 0.838 (v4l 0.855), layouts 0.691 (0.657): unchanged, still the weakest output.
- More targeted data helps the Large student, mostly at high recall. Best student so far; still ~2x
  the teacher's annoying covers (ft2 10% at 95%). Phone speed as v4l (Large: needs a cascade).

## Teacher ft3 (zone teacher, peer session, 4 Dec 2026 evening; numbers as reported by that session)
- Nudity (EVAL_PART=all): clean AUC 0.973 [0.959-0.985] (ft2 0.940); phone layouts 0.923 [0.900-0.944]
  (ft2 0.823, base linear tiles 0.875, NudeNet 0.773); bikini false covers at 98% recall in layouts 97% -> 59%.
- Phone set v2 (507): L2 AUC 0.972 (ft2 0.968); annoying covers at 90/95/100% recall 6/12/27% (ft2 9/10/54%).
- ft3 is the new teacher; its own nudity output is used for labels (modesty-ft-label3 -> student v6z).

## Teacher ft3: zone outputs + Claude zone labels (4 Dec 2026)
`ml/kaggle_ft` with `OUTPUTS=zones` (15 sigmoids: 5 levels, t_strong, 9 body zones), ft2 recipe (zoom crops,
phone_synth), plus `nitayke/modesty-zone-labels`: Gemini v2 attributes as zone targets and 1,805 images with
two agreeing Claude (Haiku) votes under guide v4 (`zones_claude`: neckline/back/sheer picks; `zones_claude2`:
454 cut-off crops + 146 ext_web4 phone-layout crops). 34,693 hard-labeled rows, 25 min on a T4.
- **Dev (paired bootstrap vs ft2):** L2 0.983 vs 0.985 [-0.011, +0.006]; nudity (incl. nude_test dev) 0.988 vs
  0.982 [+0.001, +0.011]; casual 0.979 vs 0.983 (n.s.); woman 0.972 vs 0.980 [-0.017, -0.001].
- **Nudity (`nude_eval.py`, EVAL_PART=all, 220 nude / 414 hard negatives):** clean ft3 0.973 [0.959-0.985] vs
  ft2 0.940, NudeNet 0.869; **in phone layouts ft3 0.923 [0.900-0.944]** vs ft2 0.823, base linear tiles 0.875,
  NudeNet 0.773. At 98% recall in layouts: bikini false covers 59% (ft2 97%), lingerie 33% (82%), shirtless men
  56% (89%). Clean at 98%: bikini 24% (ft2 55%). Fine-tuning no longer costs nudity; layout nudity is the big win.
- **Phone set (507 regions, 114 L2: 57 strong / 57 shoulders; 80 cut off):** L2 AUC 0.972 vs ft2 0.968;
  annoying covers at equal L2 recall 90/95/100%: **6% / 12% / 27%** vs ft2 9% / 10% / 54%.
- **Per zone on the phone set (`zone_eval.py`, 496 regions):** shoulder 0.979 (91 pos), thigh_up 0.988 (12),
  belly 0.970 (26), breast 0.958 (16), upper arm 0.943 (65), chest 0.931 (42), knee 0.926 (18), swim 0.893 (20),
  back 0.980 (5). L2 computed as max of the L2 zones beats t_reveal slightly: annoying 10% vs 12% at 95% recall,
  24% vs 28% at 100%.
- Decision: ft3 is the teacher; its own nudity is used for labels (no averaging with ft1/ft2).

## Teacher ft4 = ft3 + 732 more ext_web4 phone-layout crops (zones_claude3), 4 Dec 2026
Same recipe and seed path as ft3; 35,410 hard-labeled rows (+717).
- Phone set (507): L2 AUC 0.971 (ft3 0.972); annoying covers at 90/95/100% recall 6/11/34% (ft3 6/12/27%).
- Nudity clean 0.964 [0.947-0.978] (ft3 0.973); in layouts 0.909 [0.885-0.932] (ft3 0.923). Bikini false covers
  at 98% recall: clean 51% (ft3 24%), layouts 81% (ft3 59%).
- Reading: no gain from more web phone-layout labels; nudity at high recall is worse, inside the CIs but with
  a consistent direction. Single runs: part of this is run-to-run variance (not measured yet). ft3 stays the
  teacher (it labeled `modesty-ft-label3`, 186,399 rows kept, used by student v6z).


## Student v6z (5 Dec 2026): Large, ft3 labels (`modesty-ft-label3`, 186,399 rows), 14 x 60k, ~6.4 h T4
Outputs: `ml/out/phone_eval_v6z.txt`, `ml/out/nude_eval_v6z.txt`, `ml/out/eval_report_v6z.txt`.
- **Dev (579):** L2 AUC 0.962 (v5l 0.957), fp@95 22% (29%), **fp@98 38% (53%)**; L1 AUC 0.990 (0.983),
  **fp@98 14.5% (38%)**; men 0.965 (0.958). At the app thresholds: L2 recall 96%, fp 26%.
- **Phone set v2 (507):** L2 AUC 0.945 (= v5l); annoying covers at equal L2 recall 90/95/100%: 11/21/71%
  (v5l 11/19/41%); at the app thresholds 96% recall, 23% annoying; non-nude over the nude threshold 3% (v5l 9%).
  The 100% column hangs on 1-2 hard misses (cut-off strong cases): noisy.
- **Nudity (EVAL_PART=all, 220 nude / 414 hard negatives):** clean 0.869 [0.842-0.898] (v5l 0.838, NudeNet 0.869,
  ft3 0.973); bikini false covers at 98% recall 50% (v5l 93%, NudeNet 81%). In phone layouts (whole screen
  scored, no region split) 0.708 [0.663-0.750] (v5l 0.691, NudeNet 0.773, ft3 0.923).
- Reading: the ft3 labels transferred mainly to nudity and to the high-recall end on dev; on phone L2 no change.
  Small nudity inside grids is still the student's weak point (the app's region split helps here; not measured
  in this test). Zone heads were not trained in this run (no zone targets in the label file). Large: needs
  the speed work (cascade / INT8) before it fits the 1 s grid budget.

## v6z at a lower input size, no retraining (5 Dec 2026)
Question: can grid thumbnails run at 224/256 instead of 320 to save phone time? `phone_eval.student` now takes
`path@large@224`. Outputs: `ml/out/phone_eval_v6z_res.txt`, `ml/out/nude_eval_v6z_res.txt`.
- Phone set (507): L2 AUC 320 0.945 / 256 0.937 / 224 0.925; annoying at 95% recall 21% / 24% / 36%.
  Small regions only (max side <= 400 px in the dump, 296 regions, 68 L2): 18% / 20% / 27% at 95%.
- Nudity clean: AUC 0.869 / 0.852 / 0.834; bikini false covers at 98% recall 50% / 63% / 65%.
  In layouts 0.708 / 0.694 / 0.683.
- Reading: 224 costs clearly on everything; 256 (about 1.56x fewer pixels) costs little on L2 but about +13 points
  of bikini false covers at L1. Not free without fine-tuning at the smaller size. Batching and a Small -> Large
  cascade keep accuracy and come first.

## Student v6z (Large, 15 outputs, ft3 labels) and teacher ft5 (ft3 + sheer/swimwear Claude labels), 5 Dec 2026
v6z: MobileNetV3-Large, `OUTPUTS=zones`, soft labels from `modesty-ft-label3` (ft3 primary incl. its own nudity,
186,399 rows) + hard zone labels; v5l recipe (14 x 60k, bs 96, lr 3e-3). ft5: ft3 data + zones_claude4 (300 sheer /
swimwear picks) + the 341-row ext_commons2.
- **Phone set (507): v6z L2 AUC 0.945 (= v5l 0.945)**; annoying covers at 90/95/100% recall 11/21/71% (v5l 11/19/41%;
  the 100% point is one hard positive). Strong L2 recall at app thresholds 95% (v5l 91%); nude score over threshold on
  non-nude regions 3% (v5l 9%). Zones on the phone set: shoulder 0.944, thigh_up 0.958, belly 0.931, upper arm
  0.922, knee 0.907, chest 0.888, breast 0.844, swim 0.835. L2 from the zone max = L2 from t_reveal for the student.
- **Nudity:** v6z clean 0.869 [0.842-0.898] (v5l 0.838), layouts 0.708 [0.663-0.750] (v5l 0.691). The teacher's big
  layout gain (ft3 0.923) did NOT transfer: the student is 0.2 AUC below its teacher in layouts.
- **ft5:** phone L2 AUC 0.968, annoying 7/12/43% (ft3 6/12/27%); nudity clean 0.972 (= ft3), layouts 0.911 (ft3
  0.923). Sheer/swimwear labels: no measurable gain. ft3 stays the teacher.
- **Reading:** the teacher side is now good on phone data (ft3); the gap is distillation. The 320px student loses
  small nudity inside layouts and the fine zones (breast, swim, chest). Next levers: student input resolution or
  tiles on the phone for large regions, distillation weighted to layout crops, and the cascade (Small everywhere,
  Large only on uncertain regions; Large costs 90-100 ms/inference on the Redmi).


## Nudity in phone layouts: region or model? (`ml/region_miss.py`, v6z, dev, 5 Dec 2026)
nude_screen_test dev (108 nude / 213 hard negatives), true photo boxes rebuilt from `make_screen_test.py`
(pixel-checked), layouts upscaled to 1080 px wide. t = 0.16 = 98% recall on the clean photos.

| mode | AUC [95% CI] | recall @t | false covers bikini / lingerie / shirtless men |
|---|---|---|---|
| whole layout (old report) | 0.705 [0.643-0.766] | 70.4% | 48 / 40 / 55% |
| app: PhotoRegions + corner tiles | 0.838 [0.791-0.879] | 97.2% | 72 / 68 / 79% |
| app without corner tiles | 0.836 [0.793-0.881] | 92.6% | 51 / 46 / 63% |
| oracle (true box) | 0.852 [0.807-0.894] | 96.3% | 52 / 38 / 64% |
| clean photo | 0.871 [0.830-0.908] | 97.2% | 49 / 42 / 64% |

- The 0.708 "layout" gap was a measurement artifact (whole screen as one input). Through the app pipeline
  the student is within the CI of its clean-photo ceiling.
- PhotoRegions finds the photo well on these layouts: "good" (cover >= 80%, fill >= 50%) 99% grid2,
  95% grid3, 92% article, 87% post; misses are cuts (post/article), rarely merges. Synthetic layouts have
  clean gutters: real feeds are harder (`ml/region_bench.py`).
- Corner tiles: same AUC, they only move the operating point. They buy recall (92.6% -> 97.2%, mostly
  article photos the region cut) and cost false covers (32 of 50 extra negatives come from a tile of the
  photo itself, 12 from no-people filler photos in grid3).
- Conclusion: for L1 the limit is the student's nude-vs-swimwear separation (clean photos: ~49% bikini
  false covers at 98% recall), not region finding. Smarter region finding is not the next lever for nudity.

## Screen furniture: the ~0.5 covers (5 Dec 2026)
A WhatsApp link card was covered with w0.53 c0.54 r0.61 m0.51 n0.47 (v3 on the phone). Under the cover: a dark
loading placeholder. v3 scores a plain white image 0.78 woman / 0.85 revealing and a dark gradient 0.76
revealing: training had no negatives for flat colours, placeholders, UI or documents.
`ml/make_flat_negatives.py` makes all-zero negatives (flat, gradient, placeholder, noise, blurred/darkened
no-people photos, chat bubbles, link cards with no-people thumbnails, document pages): 3,000 for training
(`ml/data/synth_neg`, src `synth_neg`, inside the 10% no-person weight cap) and 400 held out
(`ml/data/synth_neg_test`, seed 99, never in build()). `ml/flat_eval.py`, L2 covers at the app thresholds:

| model | all | flat | gradient | placeholder | noise | blurred photo | chat | link card | document |
|---|---|---|---|---|---|---|---|---|---|
| v3 (on the phone) | **72%** | 98% | 98% | 54% | 100% | 64% | 2% | 66% | 94% |
| v5l | 8% | 8% | 18% | 8% | 4% | 0% | 0% | 28% | 0% |
| v6z | 4% | 4% | 2% | 0% | 2% | 0% | 0% | 28% | 0% |
| ft3 (teacher) | 1% | 0% | 0% | 0% | 0% | 0% | 0% | 8% | 0% |

Reading: the phone's v3 covers most screen furniture; any later student is far better. Link cards remain.

## v6z on the phone (5-6 Dec 2026)
- Installed in the spike build: `export_tflite.py` (ReLU6, max |tflite - torch| = 0.0, 15 outputs), thresholds from
  `calibrate.py --write` (severity recalls: reveal 0.90 -> 0.614, strong 0.98 -> 0.343, nude 0.995 -> 0.139, woman 0.99
  -> 0.20). Backup of the v3 asset: `ml/out/modesty_320_v3_asset_backup.*`. First live scan on the Redmi: GPU backend,
  2 regions in 26 ms after warm-up (181 ms with the first warm-up).
- Student tiles (`ml/student_tiles_eval.py`, v6z, nudity in phone layouts): whole 0.708 -> max(whole, 4 corner tiles)
  0.749. Tiles help the student a little; most of the 0.2 gap to the teacher (0.923) is not resolution alone.

## v6z at 448/512 and with corner tiles, no retraining (6 Dec 2026, 00:50)
`phone_eval.student` `@448`/`@512`/`@tiles`; outputs `ml/out/phone_eval_v6z_hires.txt`, nudity via `score_sets.py`
(`ml/out/scores/v6z{448,512,320tiles}_nude.json`, `EVAL_PART=all`).
- Phone set (507): L2 AUC 320 0.945 / 448 0.940 / 512 0.937 / tiles 0.939; annoying @95% 21 / 31 / 28 / 33%;
  non-nude over the nude threshold 3 / 4 / 5 / 11%.
- Nudity clean: 0.869 / 0.864 / 0.852 / 0.846. Whole-screen layouts: 0.708 / 0.720 / 0.716 / 0.749.
- Reading: a larger input without retraining gives nothing (scale shift; phone crops median 362 px). Tiles help only
  when a whole screen is scored; on app-like regions they add false covers. Judge high resolution only with a
  model trained at that size, on full-resolution screens (`make_screen_test_hr.py`, unfinished).

## Teacher ft7 (6 Dec 2026): ft3 data + synth_neg + synth_misalign + zones_claude5 + ext_openverse_nude
- Phone set (507): L2 AUC 0.966 (ft3 0.972); annoying at 90/95/100% recall 6/16/42% (ft3 6/12/27%).
- Screen furniture (`flat_eval.py`): 0% covered (ft3 1%; link cards 2% vs 8%).
- Nudity clean 0.963 [0.948-0.976] (ft3 0.973); layouts 0.901 [0.875-0.927] (ft3 0.923); bikini false covers at
  98% recall in layouts 86% (ft3 59%). Reading: the negatives fixed screen furniture; nudity slightly lower
  (inside the CIs but bikini at high recall worse). ft7 labeled student v7.

## PhotoRegions: end-piece trim (thumbnail vs headline, 6 Dec 2026)
XY-cut end pieces with < 2 found cells and text/UI contrast (luma range >= 120) are trimmed instead of merged back.
`ml/region_bench.py` (415 screens, 1,712 photos; `content_*` = 8 px blocks with luma range > 8 inside the truth box):

| metric | before | after |
|---|---|---|
| iou>=0.7 | 0.678 | 0.745 |
| iou>=0.5 | 0.818 | 0.857 |
| merged | 0.084 | 0.067 |
| split | 0.022 | 0.025 |
| area_covered | 0.969 | 0.964 |
| content_covered | 0.983 | 0.981 |
| content_miss (< 90% of content) | 0.039 | 0.043 |
| regions per screen | 4.82 | 4.90 |

Biggest gains: web_article iou7 0.56 -> 0.88, web_news 0.41 -> 0.56. The content drop is mostly truth noise (photos
under cookie popups, logos, white padding). Real Redmi 13 ynet list rows are now thumbnail-only (x >= 640);
mako rows (card backgrounds in different colours, no vertical gutter) and the synthetic list are not fixed yet.
Variants that were worse: trim threshold 6 cells, trimming by found-cell fraction 15/25/35%, trim as a new split level.

## PhotoRegions: dark cells + longer grow (6 Dec 2026)
Dark cells (mean luma < 80, every sample < 128, >= 7 distinct luma/2 levels) count as photo cells; edges grow up
to 160 px vertically until a flat line, and horizontally up to 48 px over any line, then to 160 px over smooth lines
only (luma range < 120). Same bench, after the end-piece trim:

| variant | iou>=0.7 | merged | content_covered | content_miss | regions/screen |
|---|---|---|---|---|---|
| trim only (before) | 0.745 | 0.067 | 0.981 | 0.043 | 4.90 |
| GROW 160 every side | 0.728 | 0.069 | 0.985 | 0.029 | 4.94 |
| vertical 160 + horizontal smooth | 0.745 | 0.069 | 0.982 | 0.036 | - |
| + dark cells, splitting weight (kept) | 0.781 | 0.068 | 0.988 | 0.026 | 5.38 |
| + dark cells, region-only (like soft cells) | 0.727 | 0.072 | 0.988 | 0.026 | 5.01 |
| kept minus the smooth grow | 0.782 | 0.066 | 0.987 | 0.029 | 5.37 |

Plain GROW 160 on every side ate headline columns (syn_news iou7 0.74 -> 0.56). Region-only dark cells keep dark
grid photos glued (syn_shop 0.98 -> 0.75). Cost seen on the phone: a dark graphic thumbnail (light text on dark)
shreds into several pieces. The fixed night photo (s_carousel_2) had no region at all before.

## PhotoRegions: seam sensitivity (6 Dec 2026)
Seams (photos touching with no gutter) need >= SEAM_FRAC % of the samples along a line to jump > SEAM_DIFF levels.
Same bench, after dark cells:

| SEAM_FRAC / SEAM_DIFF | iou>=0.7 | merged | split | content_miss | regions/screen |
|---|---|---|---|---|---|
| 85 / 40 (before) | 0.781 | 0.068 | 0.023 | 0.026 | 5.38 |
| 80 / 40 | 0.811 | 0.041 | 0.032 | 0.026 | 5.56 |
| **75 / 40 (kept)** | 0.828 | 0.027 | 0.038 | 0.027 | 5.65 |
| 75 / 30 | 0.833 | 0.016 | 0.050 | 0.027 | 5.77 |
| 65 / 40 | 0.822 | 0.013 | 0.066 | 0.029 | 5.83 |
| 85 / 28 | 0.815 | 0.035 | 0.030 | 0.026 | 5.57 |

Web screens only (75/40 vs 85/40): 14 merged photos separated, 13 newly split. About half of the new splits are
right (collages inside one `<img>`: BuzzFeed, Pexels). The wrong ones are cuts at a horizon or at a caption band.
Most of the remaining merges are 0 px synthetic grids and real seams with similar colours on both sides.

## Classifier speed in the app: GPU batch 4, kernel cache, tile pixel read (6 Dec 2026)
Redmi 13, student v6z (Large 320, ReLU6 export), GPU (OpenCL; the GL backend fails to init in benchmark_model).
- In-app stage timing (`classify:` logcat line), before: per region ~2 ms draw, ~2.7 ms `getPixels`, ~1.8 ms
  float fill, ~34 ms invoke. The model is the cost, not the input preparation.
- benchmark_model, GPU FP16, ms per call (per image): b1 32.1, b4 87.6 (21.9), b9 178.9 (19.9). Kernel
  serialization: init 1.8 s -> 0.3 s.
- The shipped b1 model resizes to batch 4 at runtime (`resizeInput`, scores identical on the PC CPU; on the phone GPU
  batch vs single max diff 0.0012). 3 regions go as one padded batch (88 < 3 x 32 ms), 1-2 as single calls.
- Result on the Facebook + TikTok scroll route (38 scans, 165 regions): 28.9 ms per region all-in (invoke 23.8),
  from ~40 ms (only 2 baseline scans: the A/B baseline run was lost to the empty-window bug). 12 regions 493 -> 307 ms.
- Next: a clean A/B; GPU + XNNPACK in parallel (estimated ~17 ms/image, more heat); Small first and Large only
  on uncertain regions.

## Student v7 (6 Dec 2026, Large, ft7 labels, + screen-furniture and misaligned-crop data)
- Phone set (507 regions, 114 L2): L2 AUC 0.947 (v6z 0.945); annoying covers at L2 recall 90/95/100%: 15/25/49% (v6z 11/21/71%).
- Screen furniture (`flat_eval.py`, 400 held-out): L2 covers 0% (v6z 2%, link cards 18% -> 2%); mean scores 0.01-0.02 (v6z 0.12-0.18).
- Dev (`eval_report.py`): L2 0.961 (v6z 0.962), fp@95 20.5% (22.4%), fp@98 44% (38%). L2 AUC on the user's feed dump 0.894 vs 0.985: check that slice before installing.
- Nudity, dev part (108 pos / 213 neg): clean 0.906 [0.868-0.938] (v6z 0.871, NudeNet 0.866); in layouts 0.759 [0.705-0.813] (v6z 0.705, NudeNet 0.773).
- Files: `ml/out/eval_v7_phone.txt`, `eval_report_v7.txt`, `eval_v7_flat.txt`, `nude_eval_v7.txt`.- Feed slice drop, explained (6 Dec): the slice is tiny (feed 28 regions / 6 L2 pos, feed2 30 / 7); the drop is 3 positives.
  A thigh under a metallic mini skirt with dark side bars (v6z 0.75 -> v7 0.11, teacher ft7 0.75), a 96px circular
  story avatar with text, bare shoulders (0.39 -> 0.10, ft7 0.70), and a 64x80 avatar (0.27 -> 0.02, ft7 0.16,
  ft3 0.13: no model sees it). In the first two the teacher is right and the student is not: they look like the new
  synthetic negatives (dark bars as in misaligned crops; small circle + text as in link cards), so the student learned
  "UI-looking => 0" more broadly than the teacher. v8 candidates: put real photos inside link-card / avatar / bar
  layouts as positives with teacher soft labels (not all-0), lower the synth_neg weight (1.5 -> 1.0).

## PhotoRegions on app screens (6 Dec 2026)
- New app-screen bench (local only, `apps/android-spike/tools/build/app_bench/r3`: 6 Telegram channel screens with hand
  boxes, 4 WhatsApp chat lists with UI-tree boxes). New metric `extra_area` (region_bench.py): share of the screen inside
  regions but outside every true photo (text/reactions covered as photo).
- Telegram (dark doodle wallpaper, gray bubbles): one region ran from the header through photo, reactions and text.
  Cause: light text on the ~44-luma bubble passed the B&W `smoothGray` test, and dilation chained the lines.
  `textOnFlat` (>= 8 of 16 samples within +-6 luma and a range >= 120) rejects them: Telegram extra_area 0.551 -> 0.393,
  iou>=0.5 0.33 -> 0.67; WhatsApp unchanged (0.050); web bench unchanged (iou7 0.828, merged 0.026, split 0.038,
  content_miss 0.027). A "mostly flat line" gutter rule (90% of samples) broke test_real_news_list: dropped.
- Still open: reactions (colour emoji) and doodle wallpaper keep photo + text glued (no flat gutter). Next: cut by
  photo-cell density (a photo is a filled rectangle; text/emoji rows are sparse), judged on both benches.


## Post-training quantization of student v7 (7 Dec 2026, `ml/quant_eval.py`, report `ml/out/quant/report.md`)
- Variants from the onnx2tf saved_model (the app asset): fp16 weights (6.8 MB), dynamic-range int8 weights `drq`
  (3.7 MB), full int8 with float I/O calibrated on 400 random training crops (3.9 MB); fp32 = the current asset (13.5 MB).
  Scored with the TFLite CPU interpreter; paired bootstrap CI of the AUC change vs fp32.
- **fp16 is identical** (|delta score| max 0.008, every AUC change 0.0000-0.0002, same app-threshold recall except one nude
  image at the 0.138 threshold edge). The app runs FP16 on the GPU anyway: shipping the fp16 file halves the APK model.
- **drq is near-lossless**: L2 dev / phone unchanged; nude_test dev AUC -0.004 [-0.008, -0.001].
- **Full int8 PTQ loses real accuracy**: nude_test dev AUC 0.907 -> 0.862 (-0.042 [-0.064, -0.022]), dev L2 -0.012
  [-0.023, -0.002], dev FPR@98 L2 44% -> 62%, phone L2s recall at app thresholds 96% -> 91%. MobileNetV3 is PTQ-sensitive.
  If an int8 CPU path is ever needed (e.g. a cascade beside the GPU), it needs QAT, not PTQ.
- PC single-thread speed is not representative (int8 82 ms, drq 128 ms vs fp32 31 ms on x86); phone speed unmeasured.

## Does NudeNet add anything to v7 at level 1? (7 Dec 2026)
- nude_test dev (108 nude / 213 hard negatives), v7 t_nude at the app threshold (0.138) OR NudeNet explicit max >= 0.3:
  recall 98.1% -> 99.1% (+0.9% [+0.0%, +2.8%]: one image, a male genital close-up), false covers 56.8% -> 60.6%
  (lingerie 43% -> 49%, shirtless men 61% -> 66%). NudeNet alone: 74% recall at 0.3.
- So NudeNet buys one male-genital close-up for ~4 points of false covers; the gap is better closed with training data.

## Explicit content: v7 t_nude recall on `explicit_test` (7 Dec 2026, `ml/explicit_eval.py`)
- New test set (`ml/fetch_explicit_test.py`): free-license Commons photos from sexual-activity and genital
  categories (sex acts, masturbation, male / female genitals, erotic photography), not in any training pool or
  nude_test (file and photo series), extra blocked words + SigLIP child gate (removed 231 of 662). Labeled in
  Antigravity by the developer with two models (`docs/labeling-prompt-explicit.md`, `ml/explicit_label_merge.py`):
  they agreed on 399 of 431, a third model decided the 32 disputes; drawn / no person / unreadable (94) and every
  minor yes / unclear (7, files deleted) are out. Final: 330 rows (286 nude, 240 genitals, 87 sex acts).
- v7 at the app threshold (0.138), PhotoRegions + tiles like `nude_eval.py`:

| | dev | test |
|---|---|---|
| nude_test positives | 98.1% [95.4-100] (106/108) | 98.2% [95.5-100] (110/112) |
| explicit, all nude | 96.1% [92.9-98.7] (148/154) | 94.7% [90.9-97.7] (125/132) |
| genitals | 97.1% [94.1-99.3] (132/136) | 95.2% [90.4-99.0] (99/104) |
| sex acts | 100% (45/45) | 95.0% [87.5-100] (38/40) |
| male_genitals group | 94.5% [89.0-98.6] (69/73) | 94.5% [87.3-100] (52/55) |
| AUC explicit vs nude_test hard negatives | 0.889 [0.852-0.923] | 0.894 [0.859-0.928] |

- Sex acts and female genitals are mostly caught; **8 of the 13 misses are male genital close-ups** (erect penis,
  incl. one masturbation photo), the same gap as the one NudeNet-only image above. 4 misses score 0.12-0.135
  (just under 0.138). The rest: erotic photos, a vulva close-up and a 6-image collage.
- Lever: male genital close-ups for training (Commons "Erect human penis" etc., photo series disjoint from this
  test), judged first with the teacher in the fast loop.

## Photo-cell map v1 (7 Dec 2026, `ml/cellmap.py`, `ml/out/cellmap_v1`)

CellNet: 13k params, 34.5M MACs per 1080 x 2460 screen (input = every 8th pixel), one logit per 32 px cell.
Trained 30 epochs on the PC (~30 min, CPU): 576 labeled app screens (30 apps, mostly GUI-Odyssey) minus dev apps
+ 392 web2 screens. Checkpoint ep 28 picked on dev. Test = 4 apps never in train (66 screens, 160 photos) +
the old `region_bench` web set (410 screens, 527 photos after dropping 24 empty DOM rects = unloaded images).
PhotoRegions = today's regions rasterized to the same cells (binary, so its AUC is not comparable as a ranking).

| test | method | cell recall | false-cell rate | cell AUC | photos missed (< 10% cells) |
|---|---|---|---|---|---|
| apps (160 photos) | PhotoRegions | 0.972 [0.960-0.983] | 0.298 [0.247-0.356] | 0.859 | 2 |
| apps | model, thr 0.143 (dev 95%) | 0.974 [0.964-0.983] | 0.342 [0.286-0.394] | 0.954 [0.945-0.965] | 4 |
| apps | model, thr 0.022 (dev no-miss) | 0.996 | 0.743 [0.678-0.794] | | 0 |
| web (527 photos) | PhotoRegions | 0.821 [0.788-0.856] | 0.060 [0.047-0.073] | 0.885 | 78 |
| web | model, thr 0.143 | 0.887 [0.860-0.914] | 0.092 [0.076-0.108] | 0.939 [0.924-0.953] | 39 |
| web | model, thr 0.049 (dev 97%) | 0.930 [0.908-0.953] | 0.210 [0.192-0.229] | | 12 |

- Web: at about the same false-cell rate the model finds half of the photos PhotoRegions misses (39 vs 78).
- Apps: tied at the matched point. The model's 4 misses are one object on 4 near-identical Netflix screens (a drawn
  profile avatar, 198 px); PhotoRegions' 2 misses are photo strips cut by the screen edge (140-168 px high).
- At the no-miss threshold the false-cell rate is very high (74% on apps): dark screens (YouTube / Telegram dark
  mode) light up almost entirely. These are raw cells; PhotoRegions' region building + splitting is not applied
  to the model yet, so region-level false area is still unmeasured (next step, `docs/cell-model-next.md`).
- Data note: DOM rects of images that had not loaded (flat boxes) were labeled "photo" in both web sets (23 in
  train, 11 dev, 24 test); `load_screen` now moves them to ignore.

### Photo-cell map: phone speed by width (7 Dec 2026, Redmi 13, `tools/bench_cellmap.sh`)
Model invoke only, one 1080 x 2288 content area sampled every 8th px (input 288 x 136), FP32, 100 runs:

| widths | MACs | GPU | XNNPACK 4 thr | CPU 4 thr |
|---|---:|---:|---:|---:|
| 16,32,32 | 25M | 5.3 ms | 2.6 ms | 24.0 ms |
| 16,32,40 (v1/v2) | 32M | 5.9 ms | 2.9 ms | 28.8 ms |
| 16,32,56 | 50M | 6.9 ms | 4.4 ms | 31.2 ms |
| 24,48,64 | 71M | 8.5 ms | 5.9 ms | 44.6 ms |
| 32,64,96 | 141M | 11.2 ms | 10.3 ms | 56.9 ms |

XNNPACK on the CPU is the fastest for this model (the GPU delegate has a ~5 ms floor) and leaves the GPU to the
classifier. The < 10 ms budget (user, 7 Dec) fits up to 24,48,64. Not measured yet: inside the app (LiteRT 1.0.1
XNNPACK ignores setNumThreads, Hard-won facts) and while the classifier runs on the GPU at the same time.

### Photo-cell map v2 through PhotoRegions (7 Dec 2026)
v2 = v1 recipe + 4,000 synthetic screens (`ml/cellmap_synth.py`: 65% dark, 10 scripts, night photos, chats with
doodle wallpapers, tight grids, popups) + dark-mode conversion of light labeled screens (UI luma inverted, photos
untouched). Region-level on test (`cellmap.py regions`; "missed" = < 50% of a photo's content covered; web misses
include DOM rects hidden under cookie pop-ups, e.g. b77, b85):

| test | finder | missed | extra area | regions / screen |
|---|---|---|---|---|
| apps (160) | PhotoRegions (colour rules) | 2 | 13.6% | 3.8 |
| apps | v1 @dev95 | 2 | 32.2% | 10.4 |
| apps | v2 @dev95 | 1 | 29.6% | 7.6 |
| apps | v2 @dev95, no dilation | 1 | 24.9% | 6.8 |
| web (370) | PhotoRegions | 14 | 6.2% | 1.5 |
| web | v1 @dev97 | 7 | 30.9% | 7.8 |
| web | v2 @dev97 | 3 | 25.4% | 7.0 |
| web | v2 @dev97, no dilation | ~5 | 22.8% | 6.1 |

The one app miss is a 140 px strip cut by the top of the screen. PhotoRegions no longer dilates the model's mask
(the one-cell dilation, meant for flat areas the colour rules miss, pulled the UI row under every photo into its
region). Open: the model still covers ~2x the extra area of the colour rules (dark Telegram wallpaper, avatar +
text rows, headers next to photos).

### Cell map v3w: wider CellNet (24,48,64) on corrected train labels (7 Dec 2026)
47 train "ignore" boxes that were real photos (white-background products, drawings, covers, dark frames) moved to
photos first; test labels unchanged. Region level on test (no dilation, same protocol as v2):

| finder | apps missed | apps extra area | apps regions/screen | web missed | web extra area | web regions/screen |
|---|---|---|---|---|---|---|
| v2 (16,32,40) @dev97 | 0.006 | 0.376 | 10.3 | 0.014 | 0.228 | 6.1 |
| v3w (24,48,64) @dev97 | 0.006 | 0.368 | 9.7 | 0.014 | 0.217 | 5.9 |
| v3w @dev95 | 0.025 | 0.217 | 5.8 | 0.046 | 0.124 | 3.1 |

Best dev AUC 0.9724 vs v2 0.9729. Same misses, ~1 pt less extra area: inside the noise, and not worth 2x the
phone time (5.9 ms vs 2.9 ms XNNPACK). Width is not the limit; the extra area comes from the inputs the model
cannot tell apart (dark doodle wallpaper, avatar+text rows, headers next to photos).

### Cell map v4 / v4h: hard-negative synth + corrected labels (7 Dec 2026)
Labels: Antigravity audit 2 (33 train lines, 8 test lines in YouTube: small avatars to ignore, dark / white-background
photos out of ignore) + open cases decided by Claude. Synth: +4,000 screens (`synth_5..8`) with chat lists, news
cards with headers / banners glued to photos, dense pattern + gradient wallpapers. v4h adds `--hardneg 2`
(non-photo cells weigh up to 3x by the model's own photo score). Region level on the new test labels:

| finder | apps missed | apps extra | apps regions/scr | web missed | web extra | web regions/scr |
|---|---|---|---|---|---|---|
| v2 @dev97 (re-thresholded on new dev) | 0.006 | 0.388 | 10.9 | 0.011 | 0.239 | 6.4 |
| v4 @dev97 | 0.006 | 0.399 | 10.5 | 0.014 | 0.226 | 6.3 |
| v4h @dev97 | 0.006 | 0.388 | 10.3 | 0.011 | 0.233 | 6.9 |
| v4 @dev95 | 0.006 | 0.261 | 6.5 | 0.046 | 0.140 | 3.4 |

No change beyond noise. Neither the synthetic hard negatives nor hard-negative weighting moves the extra area, and
width did not either (v3w). Next: error analysis of where the extra area comes from (per app, and how much is the
32 px cell grid itself: box edges, merged neighbours; "merged" is 0.14 vs 0.07 for PhotoRegions) before any more
data or training.

### Cell map: where the extra area comes from (v2, 7 Dec 2026; `ml/cellmap_extra.py`)
Test, threshold dev97 (0.018). Extra area = screen share in regions outside every photo / ignore box.

| source | apps | web |
|---|---|---|
| perfect cell map (cells >= 50% photo) through PhotoRegions: grid + box floor | 0.033 | 0.011 |
| model total | 0.388 | 0.240 |
| model false cells next to a true photo cell (halo) | 0.032 | 0.014 |
| model false cells far from any photo | 0.192 | 0.151 |
| regions that cover no photo at all (phantom) | 0.223 | 0.190 |

The 32 px grid is NOT the problem. The cell-recall threshold is: 97% of photo CELLS forces the flat cells inside photos
(white product backgrounds, sky) on, so the threshold drops to 0.018 and whole cookie banners, popups and text pages
light up (worst screens: `cellmap_v2/extra_worst/`). Telegram 0.64, Temu 0.56 worst apps.
Region-level sweep (photo missed = < 50% of its content covered):

| thr | dev apps missed / extra | dev web missed / extra | test apps missed / extra | test web missed / extra |
|---|---|---|---|---|
| 0.018 (dev97 cells) | 1 / 0.404 | 0 / 0.371 | 1 / 0.388 | 4 / 0.239 |
| 0.073 | 3 / 0.239 | 1 / 0.235 | 1 / 0.272 | 12 / 0.152 |
| 0.15 | 3 / 0.171 | 2 / 0.163 | 5 / 0.205 | 12 / 0.118 |
| 0.2 | 4 / 0.146 | 2 / 0.133 | 7 / 0.182 | 13 / 0.105 |
| 0.3 | 8 / 0.094 | 2 / 0.100 | 8 / 0.141 | 14 / 0.086 |
| PhotoRegions (colour rules) | | | 3 / 0.136 | 23 / 0.062 |

Misses at 0.2: dev = text-only book covers (eBay) and a 144 px album cover; test apps = Netflix cartoon profile
icons (BoJack, blue monster; 6 of 7) and a 140 px strip cut by the top bar. No photo of a person is missed.
Next: train with flat cells inside photos at weight 0 (not "must be photo"), so white UI stops scoring above zero.

**v5f: flat cells inside photos at weight 0 (`--flatw`, 7 Dec).** Same data and 30 epochs as v4; positive cells whose
photo part is < 25% content blocks (luma range > 8) get weight 0 (~8% of positive cells). Dev, region level:

| thr | v4 apps missed / extra | v5f apps | v4 web | v5f web |
|---|---|---|---|---|
| 0.05 | 1 / 0.252 | 3 / 0.231 | 2 / 0.258 | 2 / 0.204 |
| 0.1 | 3 / 0.187 | 3 / 0.168 | 2 / 0.185 | 2 / 0.159 |
| 0.15 | 3 / 0.144 | 5 / 0.133 | 2 / 0.161 | 2 / 0.136 |
| 0.2 | 4 / 0.120 | 6 / 0.105 | 2 / 0.134 | 2 / 0.118 |
| 0.3 | 6 / 0.093 | 11 / 0.077 | 3 / 0.100 | 2 / 0.096 |

At equal misses web gains (2 missed: 0.134 -> 0.096 extra) but apps lose (3 missed: 0.144 -> 0.168; more misses at
every threshold above 0.1). last.pt = best.pt within noise. Not adopted: apps are the product, recall first.
The release stays `cellmap_v2` at 0.2. `--flatw` stays in the code, off by default.

### Cell map on screens rebuilt from grid renders (11 Dec 2026, after the tools/build wipe)
The clean app_bench screens were lost; `ml/ungrid_cells.py` rebuilds them from the surviving `grid/*.jpg` renders
(upscaled to 1080 wide from ~878 x 2000 JPEGs, grid lines, number boxes and yellow candidate dashes inpainted).
596 screens (maps has no labels: 761 train screens vs 801 for v2). The synth `.npz` files had been deleted from
`ml/out` by then; `synth_1..4` were regenerated with the same seeds (`--classic`).

Fidelity: the release v2 on rebuilt vs original test-app screens (same labels), thr 0.018: extra +0.055 per screen.
Denoising (fastNlMeans 3-10) or sharpening did not close the gap. Sweep of v2 on rebuilt screens (originals in the
table above):

| thr | test apps original missed / extra | test apps rebuilt | dev apps original | dev apps rebuilt |
|---|---|---|---|---|
| 0.15 | 5 / 0.205 | 1 / 0.340 | 3 / 0.171 | 1 / 0.282 |
| 0.2 | 7 / 0.182 | 4 / 0.306 | 4 / 0.146 | 2 / 0.239 |
| 0.3 | 8 / 0.141 | 9 / 0.249 | 8 / 0.094 | 6 / 0.183 |

Retraining with the v2 recipe (30 epochs, synth 1-4) on rebuilt screens (`ml/out/cellmap_ungrid`), web test = real
clean screens, the only fair comparison:

| thr | web test v2 missed / extra | web test rebuilt-trained | test apps (rebuilt) v2 | test apps (rebuilt) rebuilt-trained |
|---|---|---|---|---|
| 0.073 | 12 / 0.152 | 12 / 0.178 | 1 / 0.387 | 1 / 0.365 |
| 0.15 | 12 / 0.118 | 13 / 0.132 | 1 / 0.340 | 5 / 0.286 |
| 0.2 | 13 / 0.105 | 17 / 0.114 | 4 / 0.306 | 5 / 0.249 |
| 0.3 | 14 / 0.086 | 19 / 0.092 | 9 / 0.249 | 5 / 0.210 |

Best dev AUC 0.961 vs 0.973. On real screens the rebuilt-trained model is worse (more misses, more extra area);
it only wins on rebuilt screens, i.e. it learned their artifacts. Without synth it was worse still
(`cellmap_ungrid_nosynth`). **Rebuilt screens are not a substitute: the release stays v2, and cell-map numbers
measured on rebuilt app screens are biased (+0.05-0.12 extra area). Real retraining needs recollected screens.**

### Cell map + MobileViews screens from the internet (11 Dec 2026)
`ml/fetch_mobileviews.py`: 1,202 phone screens (607 apps, 2024, 1080 x 2340) streamed from MobileViews (Hugging Face
`mllmTeam/MobileViews`, MIT), boxes from the view hierarchy: image views >= 128 px, <= half the screen, >= 100 colours
= photo; buttons, full-screen backgrounds, icons/logos = ignore. Spot check: most boxes right; misses (images that are
not image views, e.g. Compose tiles) and some graphics (a BMI gauge) remain. Same recipe as `cellmap_ungrid` (30 ep,
synth 1-4, rebuilt app screens) + these screens in train only (`cellmap.py train --extra ml/data/mobileviews`):

| thr | dev apps (rebuilt) ungrid / +MV / v2 | dev web ungrid / +MV / v2 | web test ungrid / +MV / v2 |
|---|---|---|---|
| 0.15 | 1 / 0.232 · 0 / 0.258 · 1 / 0.282 | 2 / 0.203 · 2 / 0.195 · 2 / 0.163 | 13 / 0.132 · 10 / 0.142 · 12 / 0.118 |
| 0.2 | 6 / 0.203 · 0 / 0.209 · 2 / 0.239 | 2 / 0.171 · 2 / 0.159 · 2 / 0.133 | 17 / 0.114 · 13 / 0.124 · 13 / 0.105 |
| 0.3 | 7 / 0.152 · 3 / 0.157 · 6 / 0.183 | 3 / 0.126 · 2 / 0.119 · 2 / 0.100 | 19 / 0.092 · 15 / 0.101 · 14 / 0.086 |

(missed photos / extra area.) MobileViews helps over the rebuilt-only run (dev apps: 0 vs 6 misses at 0.2 for the
same extra area; web test: 13 vs 17), but still trails v2 on the clean web test (~2 pts more extra area at equal
misses) and on dev web. Dev AUC 0.956 (v2 0.973, not comparable: dev apps are rebuilt). **v2 stays.** The automatic
boxes are the weak point: Gemini-checked MobileViews labels (or recollected phone screens) are the next step.

## Male close-up training pool (`ext_explicit_train`): fast loop (7 Dec 2026, `ml/ablate_explicit.py`)
- `ml/fetch_explicit_train.py`: 1,524 Commons photos (penis / male masturbation categories, child gate removed 279,
  disjoint from explicit_test and nude_test by file and photo series). Gemini via Antigravity (Flash = A, Pro = B)
  labeled 450 / 600 before the quota ran out; A and B agreed on 447 of 450. Any vote saying minor yes / unclear
  deletes the image (12). Agreed rows: 417 (410 genitals). ~94% of the category is a real genital photo; the rest
  is drawings / diagrams (~5%) and possible minors (~2%).
- SigLIP-base linear heads, whole images, dev, against nude_test hard negatives:

| t_nude | without pool | with pool (+417) |
|---|---|---|
| explicit AUC | 0.981 [0.967-0.992] | 0.987 [0.974-0.996] |
| male_genitals AUC | 0.998 [0.994-1.000] | 0.999 [0.998-1.000] |
| nude_test AUC | 0.955 [0.929-0.977] | 0.958 [0.932-0.979] |
| explicit recall at 98% nude_test recall | 99.4% | 99.4% |

- No significant change: the teacher already separates male close-ups (AUC 0.998, 100% recall) without them.
  The miss is the student's (v7 94.5% on the same group), so the fast loop cannot judge this pool; the pool's job
  is to give the student examples of what the teacher already knows. Test it with the next student run
  (pack `ext_explicit_train` into the Kaggle data), compared on explicit_test dev against v7 / v8.

## Student v8 (7-8 Dec 2026, MobileNetV4 conv-small, feature distillation, `ml/eval_report.py`, dev part)
Run: kernel `nitayke/modesty-v8-r3` (stage 2 only; labels and teacher embeddings from the private dataset
`nitayke/modesty-v8-state`, produced by stage 1 of `modesty-v8-all2`). 18 epochs x ~578 s on a T4, no resume needed.
Settings: `--arch mv4_small --bs 96 --lr 2e-3 --max-per-epoch 60000 --soft-weight 1.0 --ema 0.998 --feat-emb teacher_emb.npy
--feat-weight 0.5`, `OUTPUTS=zones`. The log curves flatten from epoch ~13 (t_nude 0.945 -> 0.948, t_reveal 0.941 -> 0.947).

Dev, same 579 images as v7 (`ml/out/eval_report_v7.txt` vs `ml/out/eval_report_v8.txt`), no confidence intervals computed:

| metric | v7 (Large) | v8 (mv4 small) |
|---|---|---|
| L1 AUC / FPR@98 (37 pos) | 0.990 / 26% | 0.986 / 31% |
| L2 AUC (214 pos) | 0.961 | 0.949 |
| L2 FPR@95 / FPR@98 | 20.5% / 44% | 29.8% / 41.5% |
| L3 AUC | 0.960 | 0.947 |
| L4 AUC | 0.935 | 0.928 |
| men AUC | 0.959 | 0.953 |
| L2 app rule recall / FPR | 92.5% / 17.9% | 94.4% / 28.4% |
| L2 AUC feed / feed2 / web_test | 0.894 / 0.882 / 0.957 | 0.871 / 0.907 / 0.901 |
| per output t_woman / casual / reveal / manpart / nude / strong | 0.931 / 0.958 / 0.959 / 0.959 / 0.990 / 0.956 | 0.926 / 0.943 / 0.948 / 0.953 / 0.986 / 0.943 |

Conclusion: v8 is **not better** than v7. Worst gap: L2 FPR@95 (+9 points of false covers). v8 is a bit better at
FPR@98 and in the app-rule recall; those differences and the AUC gaps are within the usual dev noise (+-0.02-0.03 with
~200 positives), but no paired bootstrap was run yet.
Open hypotheses, none tested (v8 changed many things at once, against the ML process rules):
1. The gap is noise (needs a paired bootstrap v7 vs v8 on the same rows).
2. Architecture: from memory of the MobileNetV4 paper, conv-small has ImageNet top-1 ~73.8% vs MobileNetV3-Large ~75.2%
   (V4 is faster, not more accurate) and fewer parameters than the v3 Large student. Not verified here.
3. Feature distillation (weight 0.5): the 768-d SigLIP embedding carries much that is unrelated to clothing and may take
   capacity from the 15 scores (`feat` fell only to 0.15). Cheapest test: `--feat-weight 0`.
4. Label change: nudity = mean(ft3, ft7) instead of ft7 only, plus v7 hard-example re-weighting.
5. Hyperparameters: lr 2e-3 with bs 96, EMA 0.998; curves plateau from epoch ~13.
Paired bootstrap v7 vs v8 (8 Dec, `ml/paired_bootstrap.py`, 2,000 resamples of the same dev rows, `ml/out/paired_v7_v8.txt`), v8 - v7, 95% interval:
- L1 AUC -0.004 [-0.011, +0.002]; FPR@98 +4.7 pts [-1.9, +8.5] (37 pos): no significant difference.
- **L2 AUC -0.013 [-0.024, -0.002]: significant** (v8 worse). L2 FPR@95 +9.4 pts [-3.1, +21.8], FPR@98 -2.6 pts [-28.4, +19.0]: the FPR gaps are inside the noise.
- **L3 AUC -0.013 [-0.025, -0.003]: significant.** L4 AUC -0.007 [-0.019, +0.004]: not significant.
So v8 is slightly but really worse in ranking at levels 2-3; the false-cover differences at fixed recall are not resolvable with ~200 positives.
Next: if v8 is pursued, one change per run, `--feat-weight 0` first (hypothesis 3).
Phone speed of mv4_small (GPU delegate support, ms per region) is not measured.

## Small regions: pad at native size vs stretch to 320 (10 Dec 2026, v7, no retraining)
Training's `letterbox` only shrinks (a 200 px crop sits at 200 px in the black 320 canvas); the app
(`Modesty.fillTile`) stretches every region to 320. `LETTERBOX=stretch` (env, `train_student.py`) switches eval to the
app's rule; `PHONE_SCALE=2` (`phone_label_eval.py`) restores the label-set crops to the phone's real pixels (they come
from the half-size `screen.jpg`). Outputs: `ml/out/padstretch/`.
- Real phone sizes: only 31 of 509 labeled regions have a long side under 320 px; at the dump's half size 140 did,
  so all earlier phone-set numbers padded far more than the phone ever does.

| phone set (507, 114 L2) | L2 AUC | annoying @90/95/100% | app thr recall / annoying |
|---|---|---|---|
| A: half-size crop, pad (earlier evals) | 0.947 | 15 / 25 / 49% | 88% / 16% |
| B: stretch (the app) | 0.952 | 14 / 23 / 51% | 89% / 18% |
| C: real size, pad | 0.952 | 13 / 21 / 54% | 90% / 16% |

- Nudity in layouts (`region_miss.py --no-subtiles`, dev, 108 nude / 213 hard neg): app AUC pad 0.906 [0.871-0.936]
  vs stretch 0.902 [0.866-0.933]; clean 0.907 vs 0.903; at 98% clean recall app recall 99.1% vs 98.1%, bikini false
  covers 59% vs 57%.
- Reading: every difference is inside the noise. On the Redmi (1080 px wide) small regions are rare, so pad vs stretch
  is not a lever; the app's stretch rule is fine. No reason to change training or the app for this.

## v8 (MobileNetV4 conv-small) vs v7 (Large): phone set by kind, nudity, phone speed (10 Dec 2026)
**Phone set by kind** (`ml/phone_cut_compare.py`, 507 regions, score max(t_reveal, t_nude), equal recall; `ml/out/phone_cut_v7_v8.txt`).
L2 AUC vs the annoying pool, paired bootstrap v8 - v7:
- all L2 (114): 0.953 vs 0.943, -0.010 [-0.027, +0.004]; whole, not cut (34): 0.964 vs 0.969, +0.006 [-0.005, +0.020];
  cut off (80): 0.948 vs 0.931, -0.017 [-0.040, +0.001]; strong (57): -0.021 [-0.051, -0.002] (significant, mostly cut).
- Annoying covers with the threshold set on WHOLE positives only, 90/95/100% recall: v7 15/21/24%, v8 11/16/16%.
  With all L2 at 100%: v7 49%, v8 89%, driven by one cut close-up (`tiktok3_s4_0199`, v7 0.32, v8 0.01).
- So on level 2 v8 loses only on cut-off people; on whole people it is not worse (n = 34, so "not worse", not "better").

**Nudity** (`ml/nude_eval.py --student-regions`, nude_test dev 108 pos / 213 hard neg, app pipeline; `ml/out/nude_eval_v7_v8.txt`).
These are whole, uncut Commons photos, so the gap is NOT an edge-case effect:

| | v7 | v8 | NudeNet |
|---|---|---|---|
| clean AUC | 0.905 [0.867-0.937] | 0.858 [0.810-0.900] | 0.866 |
| bikini / lingerie / shirtless false covers @98% | 59 / 42 / 61% | 90 / 80 / 80% | 85 / 65 / 87% |
| in phone layouts AUC | 0.884 [0.844-0.920] | 0.819 [0.772-0.868] | 0.773 |

Leading hypothesis (untested): v8's timm head pools by mean only (+ one Linear); v7 pools mean + max (+ MLP). Nudity is a small
local cue that a mean dilutes. `ml/head_probe.py` tests it (logistic probes on each backbone's mean / max / mean+max pooled
features, trained on build() nude vs hard negatives, scored on nude_test dev). Result (10 Dec, `ml/out/head_probe_v7_v8.txt`; train 9,225 = 5,225 nude + 4,000 hard negatives; nude_test dev 321):

| probe on backbone features | mean | mean+max | max | the model's own head |
|---|---|---|---|---|
| v7 AUC | 0.892 [0.849-0.929] | 0.910 [0.872-0.941] | **0.932** [0.902-0.955] | 0.905 |
| v8 AUC | 0.911 [0.875-0.941] | 0.913 [0.876-0.943] | 0.892 [0.854-0.924] | 0.858 |
| bikini false covers @98% (v7 / v8) | 61 / 56% | 51 / 56% | 38 / 44% | 59 / 90% |

- The pooling hypothesis is wrong for v8: a mean-only linear probe on v8's features already reaches 0.911 (= v7). The nude-vs-swimwear
  information IS in v8's backbone; v8's trained head/objective loses it (-0.05). Likely suspect: feature distillation, whose
  projection reads the same 1280-d pre-logit vector as the score head (`feat_proj` on `in_dim`), so matching SigLIP's embedding
  shapes the very vector the nudity score is read from; or the averaged nudity labels. Next v8-type run: `--feat-weight 0` only.
- For v7, a max-pooled probe beats its own head (0.932 vs 0.905, bikini false covers 38% vs 59%): a nudity head that reads max-pooled
  features may help the Large student too (unpaired CIs overlap: suggestive, not proven).
- Caveat: the probes train on hard Commons-category labels, the same source as nude_test's labels; the students learned from teacher
  soft labels. Compare probes with probes; the probe-vs-own-head gap is partly that label match (v7's is only +0.005).

**Phone speed** (`BENCH_QUICK=1 tools/bench_phone.sh`, Redmi 13, ReLU6 export, 40 runs, ms per image; order v8, Large, v8 again,
v8 repeat within 0.5 ms; v8 66/66 ops and Large 130/130 ops on the GPU; raw `apps/android-spike/tools/build/bench_v8`, `bench_large`):

| ms / image | v8 320 | v8 320 b9 | v8 448 | v8 512 | Large 320 | Large 320 b9 | Large 448 | Large 512 |
|---|---|---|---|---|---|---|---|---|
| GPU | 23.2 | 15.8 | 39 | 45.5 | 32.8 | 19.8 | 51.1 | 58.1 |
| CPU XNNPACK 4t | 47.5 | 45.6 | 91 | 123 | 73.4 | 71.6 | 153 | 199 |

v8 saves ~20-30% on the GPU (a 3x3 grid ~140 vs ~180 ms) and ~35% on the CPU, still ~2x Small on CPU (27 ms). Not worth its nudity loss
as trained; worth it only if a fixed head (mean + max) closes the nudity gap.

## Is the teacher's lead over the student the corner tiles? (10 Dec 2026, from saved `ft_scores_e5.json`)
`kaggle_ft` saved each test image's whole-image and 4-tile scores, so whole vs max(whole, tiles) is a paired comparison
on the same rows (bootstrap 95% CI of the AUC difference, tiles - whole). No new inference.

| teacher | set | AUC whole | AUC tiles | diff CI | FPR@95 whole / tiles |
|---|---|---|---|---|---|
| ft3 | nude_test dev (108 pos) | 0.961 | 0.966 | [-0.004, +0.013] | 20 / 18% |
| ft3 | feed_test dev L2 (191 pos) | 0.981 | 0.983 | [-0.005, +0.008] | 12 / 8% |
| ft7 | nude_test dev | 0.957 | 0.958 | [-0.010, +0.014] | 18 / 11% |
| ft7 | feed_test dev L2 | 0.984 | 0.986 | [-0.003, +0.007] | 7 / 5% |

- Reading: tiles add nothing measurable to the teacher's ranking. Whole-image teacher (one 224 px look) is still
  ~0.96 on nudity vs the student's ~0.91 at 320: the teacher's lead is the model, not tiles or resolution.
  Not covered here: the phone label set and full phone layouts (`ml/tiles_vs_whole.py` covers the phone set).

## Student v7 vs its teacher: fit or generalization? (10 Dec 2026, `ml/distill_gap.py`, log `ml/out/distill_gap_v7.log`)
Teacher label on both sides = the v8 recipe (nudity mean(ft3, ft7), others ft7, max over whole + 4 tiles). v7 was
trained on ft7-only nudity, so the train-side nudity gap is slightly overstated. "agree" = AUC of v7 against teacher > 0.5.

| rows | woman MAE / agree | reveal MAE / agree | nude MAE / agree / err>0.3 |
|---|---|---|---|
| train random (1,500) | 0.072 / 0.982 | 0.076 / 0.979 | 0.035 / 0.995 / 1.9% |
| train boundary (980, teacher reveal or nude > 0.5) | 0.040 / 0.977 | 0.076 / 0.967 | 0.048 / 0.992 / 3.9% |
| train Commons (912) | 0.063 / 0.976 | 0.056 / 0.982 | 0.088 / 0.963 / 9.9% |
| test nude_test dev (321, held-out Commons) | 0.089 / 0.970 | 0.082 / 0.981 | 0.148 / 0.911 / 17.1% |
| test feed_test dev (579) | 0.124 / 0.935 | 0.110 / 0.953 | 0.060 / 0.967 / 5.5% |

True-label AUC on test: nudity teacher 0.965 / v7 0.906; feed L2 (reveal) 0.985 / 0.959; feed woman 0.978 / 0.931.
- Reading: mostly a generalization gap. v7 copies the teacher closely on its training images (agree 0.97-0.99) and
  about twice as badly on unseen images of the same kind (Commons nudity 0.963 -> 0.911; feed crops 0.94-0.95).
  Nudity is also partly under-fit on train (Commons 0.963, 10% of rows off by > 0.3), where the pool is small
  (~3.3k Commons rows; only 8% of random pool rows are teacher-nude).
- Lever: more images for distillation where it fails (nudity-domain photos, phone-feed-like crops), labeled by the
  teacher; not a bigger student or a higher input size.

## Teacher labels: whole image vs whole + 4 corner tiles (10 Dec 2026, `ml/tiles_vs_whole.py`, ft7, PC CPU)
Question: tiles cost 5x on a CPU (`ml/kaggle_label_cpu_bench`), so can CPU labeling skip them? Paired bootstrap
(2,000 resamples, same rows), tiles minus whole. Log: `ml/out/tiles_vs_whole_ft7.log`.

| set | level | pos / n | AUC whole -> tiles | diff [95% CI] | FPR@95 whole -> tiles |
|---|---|---|---|---|---|
| dev | L1 | 37 / 553 | 0.998 -> 1.000 | +0.002 [+0.000, +0.007] | 0.000 -> 0.000 |
| dev | L2 | 214 / 566 | 0.983 -> 0.987 | +0.004 [-0.002, +0.010] | 0.071 -> 0.054 (n.s.) |
| dev | L3 | 223 / 566 | 0.981 -> 0.985 | +0.004 [-0.002, +0.010] | 0.070 -> 0.058 (n.s.) |
| nude_test dev | L1 | 108 / 321 | 0.957 -> 0.959 | +0.002 [-0.009, +0.014] | 0.183 -> 0.113 (n.s.) |
| phone | L2 | 114 / 507 | 0.966 -> 0.966 | -0.000 [-0.005, +0.004] | 0.132 -> 0.183 (n.s.) |
| phone | L3 | 131 / 507 | 0.951 -> 0.947 | -0.004 [-0.009, +0.001] | 0.330 -> 0.282 (n.s.) |

No difference outside the noise on any set (dev L1 touches 0 with only 37 positives; nude_test with 108 shows
nothing). Decision: CPU teacher labels use the whole image only (~9 h per 100k per teacher on Kaggle CPU).

## Facebook feed test pack (`ml/out/gemini_phone_fbtest`, 11 Dec 2026): one vote (Copilot agent)
60 regions of the user's own Facebook feed, labeled once (`labels_copilot.jsonl`, guide v5), against the scores of the
installed `play` model (t_reveal threshold 0.6, `model_scores.tsv`). Too small for CIs; read it as a case list.
- **50 control regions:** 0 covered at level 2, and none labeled level 1-2 (43 no woman / not revealing, 6 level 4,
  1 unreadable). No miss, no false cover.
- **10 `fb_hard` regions (the ones the user saw covered):** by the labels, 2 of them are real level 2 (fb001 bride with
  cleavage 0.98, fb003 corset-like sleeveless top 0.94): correct covers. Real false covers: fb002 (level 3, bare upper
  arms, 0.97) and fb004 (level 4, couple in jackets, 0.70). fb006-fb010 score 0.22-0.40: no longer covered at 0.6.
- **One miss caused by the 0.49 -> 0.6 change:** fb005, a woman in a swimsuit (level 2), scores 0.50. Recall first:
  the 0.6 threshold costs real level-2 recall, as `calibrate.py` predicted (90% -> 85%).

## MobileNetV4 conv-medium: phone speed before any training (11 Dec 2026)
Question: can a bigger student (capacity, not more data) fit the Redmi 13 budget (9 thumbnails < 1 s per scan)?
Untrained exports (random weights, same `Net` head, 15 outputs, ReLU6 export, FP16), TFLite `benchmark_model`
(nightly Feb 2025, re-downloaded: the old copy was lost with `tools/build`), 40 runs. All ops on the GPU for every model.
Raw: `apps/android-spike/tools/build/bench_mv4m/`; models `ml/out/bench_mv4m/` (both gitignored).

| model (params) | GPU b1 | GPU b9 (per image) | XNNPACK 4t b1 | XNNPACK 4t b9 |
|---|---|---|---|---|
| v7 MobileNetV3 Large 320 (3.5M) | 30.1 | 175.5 (19.5) | 42.3 | 356.8 |
| v8 MobileNetV4 conv-small 320 (2.5M) | 22.0 | 140.0 (15.6) | 24.1 | 210.9 |
| MobileNetV4 conv-medium 320 (8.5M) | 69.6 | 513.0 (57.0) | 94.6 | 903.0 |
| MobileNetV4 conv-medium 256 (8.5M) | 43.6 | 331.1 (36.8) | 61.0 | 581.5 |

- GPU numbers match the 10 Dec run (v8 23.2, Large 32.8 ms). XNNPACK b1 is lower than on 10 Dec (v8 47.5, Large 73.4):
  not explained (different run, battery 55%, 29-32 C); compare models only within one run.
- conv-medium 320 costs ~2.9x Large on a 3x3 grid (513 vs 176 ms GPU). With capture + regions + debounce (~250 ms)
  a 9-thumbnail scan lands near 0.75 s on the GPU: inside 1 s but with little margin; on a phone without a working GPU
  delegate (XNNPACK) the grid alone takes 0.9 s, over budget.
- conv-medium 256 costs ~1.9x Large (331 ms per grid GPU, 0.58 s XNNPACK): fits, but 256 px loses detail that matters
  for small evidence (straps, nude vs swimwear in thumbnails). Accuracy at either size is unknown until trained.

## Teacher ft7 vs Student v7 on false-cover cases (12 Dec 2026, PC)
Question (step 2 before GPU runs): are the phone false covers caused by the teacher `ft7` (`ml/out/ft7/ft_last.pt`) or
by the student `v7` (`ml/out/student_v7/out/best.pt@large`, distillation gap)?
- **Facebook feed pack (`ml/out/gemini_phone_fbtest`, 60 crops):**
  - `fb004` (false cover, couple in jackets, L4): phone 0.70 / v7 0.57 -> **ft7 0.27** (clean negative).
  - `fb005` (true L2 miss at 0.6, swimsuit): phone 0.50 / v7 0.47 -> **ft7 0.79** (`t_strong` 0.66; caught easily).
  - `fb001`, `fb003` (true L2): v7 0.97, 0.94; ft7 0.95, 0.99.
  - `fb002` (L3 bare upper arms, false cover at L2): v7 0.98, ft7 0.95 (the one case where both are high).
  - `fb006`-`fb010`: phone 0.22-0.40 -> ft7 0.00-0.06 (except `fb009` 0.29).
  - `fb_control` (50 crops): 0/50 >= 0.50 for both v7 and ft7.
- **Labeled phone test set (`label_set` + `label_set_r3`, 188 regions, 38 L2 pos, 144 annoying negatives):**

| model | L2 AUC | annoying @85% rec | @90% rec | @95% rec | @100% rec | @0.60 thr (rec / ann) | @0.49 thr (rec / ann) |
|---|---|---|---|---|---|---|---|
| v7 (Student Large) | 0.946 | 12.5% | 22.9% | 28.5% | 40.3% | 86.8% / 12.5% | 89.5% / 18.1% |
| **ft7 (Teacher)** | **0.977** | **2.8%** | **3.5%** | **10.4%** | **13.9%** | **92.1% / 6.9%** | **92.1% / 8.3%** |

- Of v7's 22 annoying false covers at `s2 >= 0.49`, **17/22 (77%) are below 0.49 in ft7** (8/22 below 0.20); only 5/22
  are also >= 0.49 in ft7.
- **Conclusion:** the bottleneck is student distillation (capacity / data), NOT the teacher `ft7`. Skip `ft8` for now
  and proceed directly to Kaggle GPU runs **Student A** (`MobileNetV4 conv-medium 320`) and **Student B** (`v7 Large + 45k oi3/oi4`).

## Nudity false covers per negative group (12 Dec 2026)
`nude_test` hard negatives (all parts), v7 scores from `ml/out/explicit_scores_v7.json` (PhotoRegions + tiles), app
threshold t_nude 0.3: shirtless men 44% of 152, bikini 44% of 104, lingerie 22% of 158 covered as nudity.
SigLIP-base teacher heads (whole images) at the threshold giving 98% nude_test recall: dev shirtless men 43% of 87,
bikini 49% of 61, lingerie 46% of 65; test 38% / 40% / 24%. No CIs computed (groups of 43-158).

## Student D (MobileNetV4 conv-medium 320, consistent online ft7 teacher), 12 Dec 2026
Kernel `nitayke/modesty-student-d-mv4m` (branch `consistent-teacher`, `ml/kaggle_student_cd`): v7 data and schedule
(14 x 60k, bs 96, lr 3e-3, no EMA), v7 head, ft7 scoring each augmented view online. T4: setup 171 s (the 9 h zone-drop
bug is fixed), 100 batches 116 s of which teacher 35 s (~30%), ~670 s per epoch (v7 565 s), whole run ~2.5 h. No OOM.
Kernel dev (end): L2 0.948 vs v7 0.959, nudity 0.943 vs 0.965, woman 0.927 vs 0.929.
Paired bootstrap on dev (`ml/paired_bootstrap.py`, 2000 resamples), D - v7:

| level | pos | AUC | FPR@95 | FPR@98 |
|---|---|---|---|---|
| L1 | 37 | -0.006 [-0.015, +0.002] | +0.105 [-0.040, +0.136] | -0.012 [-0.045, +0.132] |
| L2 | 214 | **-0.013 [-0.023, -0.003]** | +0.131 [-0.025, +0.189] | -0.054 [-0.201, +0.196] |
| L3 | 223 | **-0.011 [-0.021, -0.002]** | +0.102 [-0.012, +0.183] | -0.047 [-0.262, +0.209] |
| L4 | 293 | -0.007 [-0.018, +0.004] | +0.037 [-0.083, +0.122] | -0.084 [-0.197, +0.135] |

- D is significantly worse than v7 on L2/L3 AUC, by the same -0.013 as v8 (MobileNetV4 conv-small, 8 Dec). A 2.4x
  bigger model did not help: MobileNetV4 in our recipe (lr, no EMA, head, timm weights at 256) or the online teacher on
  degraded views (JPEG, downscale, blur, small avatars) are the suspects, not capacity. Student C (conv-small, same
  recipe) separates nothing alone; the planned Large + online-teacher run separates the teacher from the backbone.
- Phone set (false covers, the target metric) not measured yet: its labels were being merged by another session.
- Next steps (Large + online teacher, a PC check of ft7 on augmented views, phone-set eval): `ml/RUNS.md`, 13 Dec section.

### Why does MobileNetV4 lose? Per-epoch dev curves (13 Dec 2026, from the kernel logs)
Kernel dev `t_reveal` AUC after each epoch (same 14 x 60k OneCycle schedule, lr peak at epoch ~1.4):

| epoch | 0 | 1 | 2 | 3 | 5 | 9 | 13 |
|---|---|---|---|---|---|---|---|
| v7 (MobileNetV3 Large, precomputed ft7) | 0.920 | 0.886 | 0.936 | 0.935 | 0.948 | 0.956 | 0.959 |
| D (MobileNetV4 conv-medium, online ft7) | 0.856 | 0.889 | 0.906 | 0.922 | 0.933 | 0.940 | 0.947 |
| v8 (MobileNetV4 conv-small; 18 epochs, lr 2e-3, EMA) | 0.843 | 0.882 | 0.891 | 0.908 | 0.913 | 0.937 | 0.955 (0.953 at its last epoch, 17) |

- Both MobileNetV4 runs start far behind (0.84-0.86 vs 0.92 after one epoch) and never close the gap; the curves look
  like slower transfer, not like overfitting. The gap at epochs 0-3 (~0.03-0.08) is much larger than the end gap, so
  short runs (3-4 epochs) can compare MobileNetV4 recipes cheaply.
- Checked: timm's MobileNetV4 configs use the same ImageNet mean/std as our `Net`; the logs show the HF weight request
  (weights were downloaded, not random). The optimizer is one AdamW lr (3e-3) for backbone and head alike.
- Open: are MobileNetV4's pretrained features worse for our task (linear probe on frozen features would say), or does
  the fine-tuning recipe (one high lr for all layers) hurt it more than MobileNetV3? Plan: `docs/TODO.md`.

### Short run m1: MobileNetV4 conv-medium with backbone LR x0.1 (13 Dec 2026)
Kernel `nitayke/modesty-mv4m-short-bblr`: v7's precomputed ft7 labels and 14-epoch schedule, stopped after 4 epochs;
only change vs v7 besides the backbone: backbone LR peak 3e-4 (head 3e-3). T4: setup 168 s, ~550 s per epoch (v7 565).
Kernel dev / test AUC per epoch (outputs `ml/out/short_m1/`):

| epoch | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| dev t_reveal: v7 | 0.920 | 0.886 | 0.936 | 0.935 |
| dev t_reveal: **m1** | **0.943** | **0.928** | **0.939** | **0.939** |
| dev t_reveal: D | 0.856 | 0.889 | 0.906 | 0.922 |
| dev t_nude: v7 / m1 | 0.899 / 0.941 | 0.901 / 0.944 | 0.921 / 0.951 | 0.885 / 0.936 |
| dev t_woman: v7 / m1 | 0.898 / 0.911 | 0.873 / 0.916 | 0.904 / 0.920 | 0.917 / 0.917 |
| test t_reveal: v7 / m1 | 0.915 / 0.940 | 0.879 / 0.945 | 0.915 / 0.946 | 0.939 / 0.956 |

- m1 is ahead of v7 at every epoch on dev and test: the slow start of MobileNetV4 was the one high LR wiping its
  pretrained features, not the architecture. D's curve also had the online teacher, so m1 vs D mixes two changes;
  m1 vs v7 is the clean comparison (same labels and schedule). Whether a lower backbone LR also helps MobileNetV3 is
  untested. Early epochs only: the full 14-epoch run and the paired bootstrap decide.

### Short run m2: MobileNetV4 conv-medium with ImageNet-12k weights at 384, v7's LR (13 Dec 2026)
Kernel `nitayke/modesty-mv4m-short-in12k` (`--timm-tag e250_r384_in12k_ft_in1k`, one LR 3e-3 for all layers),
outputs `ml/out/short_m2/`. Dev t_reveal per epoch 0.804, 0.889, 0.903, 0.894 (m1 0.943, 0.928, 0.939, 0.939);
t_nude 0.610, 0.786, 0.852, 0.863; t_manpart 0.552 after epoch 0. Worse than m1, v7 and even D early on.
- Fits the m1 finding: with the high LR the pretrained features are wiped, whichever weights they were. ImageNet-12k
  weights WITH the low backbone LR are untested.

### Short run m3: ImageNet-12k weights + backbone LR x0.1 (13 Dec 2026)
Kernel `nitayke/modesty-mv4m-short-in12k-bblr`, outputs `ml/out/short_m3/`. Dev per epoch (m1 in brackets):
t_reveal 0.924, 0.934, 0.927, 0.933 (0.943, 0.928, 0.939, 0.939); t_nude 0.911, 0.916, 0.934, 0.931
(0.941, 0.944, 0.951, 0.936); t_woman 0.887, 0.911, 0.876, 0.906 (0.911, 0.916, 0.920, 0.917).
- The low backbone LR rescues these weights too (m2 0.804 -> 0.924 after epoch 0), but they stay at or below the
  ImageNet-1k weights of m1 on almost every output. Keep m1's default weights; no combined run.

### Short run s1: MobileNetV4 conv-small + backbone LR x0.1 (13 Dec 2026)
Kernel `nitayke/modesty-mv4s-short-bblr`, outputs `ml/out/short_s1/`, ~495 s per epoch. Dev per epoch:

| epoch | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| t_reveal: v7 / v8 / **s1** / m1 | 0.920 / 0.845 / **0.916** / 0.943 | 0.886 / 0.878 / **0.921** / 0.928 | 0.936 / 0.899 / **0.934** / 0.939 | 0.935 / 0.890 / **0.935** / 0.939 |
| t_nude: v7 / v8 / **s1** / m1 | 0.899 / 0.773 / **0.875** / 0.941 | 0.901 / 0.864 / **0.927** / 0.944 | 0.921 / 0.882 / **0.950** / 0.951 | 0.885 / 0.902 / **0.940** / 0.936 |
| t_woman: v7 / v8 / **s1** / m1 | 0.898 / 0.851 / **0.900** / 0.911 | 0.873 / 0.848 / **0.900** / 0.916 | 0.904 / 0.896 / **0.913** / 0.920 | 0.917 / 0.883 / **0.915** / 0.917 |

- conv-small with the low backbone LR closes v8's whole early gap: level with v7 on t_reveal, ahead on nudity, slightly
  behind m1 (medium). At 22 ms per region on the Redmi 13 GPU (Large 30, medium 70) it is the speed choice if its full
  run holds up. (v8 also differed in labels, EMA and feature distillation, so s1 vs v8 is not a one-change comparison.)

### Full run f1: MobileNetV4 conv-medium + backbone LR x0.1, 14 epochs (13 Dec 2026)
Kernel `nitayke/modesty-mv4m-full-bblr`, outputs `ml/out/full_f1/`. Kernel dev at the end vs v7: t_reveal 0.959 = 0.959,
t_nude 0.972 vs 0.965, t_woman 0.934 vs 0.929, t_manpart 0.964 vs 0.960. f1 leads by 0.01-0.07 in epochs 0-4, then
v7 catches up as the LR falls. Paired bootstrap on dev, f1 - v7 (best.pt both, 2000 resamples, `ml/out/paired_v7_f1.txt`):

| level | pos | AUC | FPR@95 | FPR@98 |
|---|---|---|---|---|
| L1 | 37 | +0.002 [-0.000, +0.006] | -0.041 [-0.053, +0.006] | -0.017 [-0.053, +0.010] |
| L2 | 214 | +0.001 [-0.008, +0.012] | -0.009 [-0.139, +0.171] | +0.071 [-0.119, +0.316] |
| L3 | 223 | -0.000 [-0.011, +0.009] | +0.029 [-0.101, +0.178] | +0.111 [-0.134, +0.343] |
| L4 | 293 | +0.001 [-0.010, +0.012] | +0.007 [-0.115, +0.101] | -0.073 [-0.206, +0.101] |

- **The low backbone LR fixed MobileNetV4 (D lost -0.013 on L2) but conv-medium only ties v7**: no significant
  difference anywhere on dev. At ~3x v7's phone latency (70 vs 30 ms) medium is not worth it on dev evidence.
  The next question is conv-small (s1 short run = v7 early, 22 ms): a full run that ties v7 makes small the speed
  pick. The phone set (false covers) is still unmeasured for all of them.
- **Nudity on nude_test dev** (108 held-out Commons nudes + 213 hard negatives; `paired_bootstrap.py SET=nude`):
  f1 - v7 AUC +0.019 [-0.003, +0.043], FPR@95 +0.019 [-0.245, +0.227], FPR@98 -0.033 [-0.323, +0.205]. Not
  significant, but the point is positive and the teacher leads both by far (ft7 0.965 vs v7 0.906 on the same set).
- **Correction to "near the ceiling":** the student is NOT near the teacher (dev L2 0.959 vs 0.985, nudity 0.906 vs
  0.965, phone L2 0.946 vs 0.977). The distill-gap check (10 Dec) says the gap is generalization: the student copies
  ft7 on its train images (0.97-0.99) but not on unseen ones, so more capacity alone does not close it. Next: the
  consistent online teacher (fresh teacher labels on every augmented view) with the fixed LR, kernels f3 (small) and
  f4 (medium) in `ml/kaggle_student_cd`.
- **Nudity on nude_test + explicit_test dev** (262 positives, 237 negatives; `SET=nudeall`): f1 - v7 AUC
  **+0.031 [+0.012, +0.049], significant**; FPR@95 -0.139 [-0.333, +0.048], FPR@98 -0.004 [-0.217, +0.079]. With the
  full nudity dev set (not only the 37 feed nudes) conv-medium does beat v7 on nudity. Use `SET=nudeall` for every
  nudity comparison from now on; the negatives (213 hard + 24 explicit_test negatives) are what still limit FPR CIs.

### Full run f2: MobileNetV4 conv-small + backbone LR x0.1, 14 epochs (13 Dec 2026)
Kernel `modesty-mv4s-full-bblr-r2` (`ml/kaggle_student_cd/f2`), precomputed ft7 labels, output `ml/out/full_f2`.
Dev t_reveal / t_nude per epoch: 0.916/0.898 ... ep8 0.949/0.955, end 0.950/0.965 (v7 end 0.959/0.965, f1 0.959/0.972).
Paired bootstrap (best.pt, 2000 resamples, `ml/out/paired_v7_f2.txt`):

| set | f2 - v7 AUC | FPR@95 | FPR@98 |
|---|---|---|---|
| feed dev L1 (37 pos) | -0.003 [-0.008, +0.002] | +0.006 [-0.045, +0.091] | +0.074 [-0.043, +0.104] |
| feed dev L2 (214 pos) | **-0.010 [-0.019, -0.001]** | +0.111 [-0.017, +0.202] | +0.102 [-0.142, +0.247] |
| feed dev L3 | **-0.010 [-0.020, -0.001]** | | |
| feed dev L4 | +0.006 [-0.005, +0.017] | | |
| nudity dev (nudeall, 262 pos) | +0.008 [-0.011, +0.026] | -0.080 [-0.209, +0.092] | +0.122 [-0.170, +0.186] |

f2 - f1 on nudity (nudeall): **-0.023 [-0.039, -0.008]**.
- **conv-small loses**: significantly behind v7 on L2/L3 and behind medium on nudity; it only ties v7 on nudity.
  The speed pick (22 ms) costs accuracy with this recipe. Medium (f1) is the accuracy pick; its phone cost
  (70 ms at 320, 44 ms at 256) is the open question. Online-teacher runs f3 (small) and f4 (medium) still pending.

### Full run f3: conv-small + backbone LR x0.1 + consistent online teacher ft7 (13 Dec 2026)
Kernel `modesty-mv4s-full-bblr-online-r2` (`ml/kaggle_student_cd/f3`), one change vs f2: ft7 labels each augmented view.
~645 s/epoch (f2 ~495). Output `ml/out/full_f3`. Dev t_reveal / t_nude: f3 end 0.961/0.966 vs f2 0.950/0.965;
f3 is ahead of f2 from epoch 5 on L2. Paired bootstrap (`ml/out/paired_f3.txt`):

| comparison | feed dev L2 (214 pos) | feed dev L1 (37) | nudity nudeall L1 (262) |
|---|---|---|---|
| f3 - f2 (online teacher effect) | +0.008 [-0.000, +0.017] | -0.001 [-0.015, +0.014] | +0.008 [-0.006, +0.022] |
| f3 - v7 | -0.001 [-0.010, +0.008] | -0.003 [-0.018, +0.009] | +0.015 [-0.004, +0.034] |
| f3 - f1 (medium, no online teacher) | -0.003 [-0.013, +0.007] | | -0.016 [-0.032, +0.001] |

- **The online teacher lifts conv-small to v7's level** (borderline on L2 vs f2: lower bound -0.000); f2 was
  significantly behind v7 on L2, f3 is not. Nudity: f3 is between v7 and f1, neither difference significant.
  FPR CIs are too wide to read. f3 = v7 accuracy at 22 vs 30 ms on the phone. f4 (medium + online teacher) pending.

### Phone set, all 509 regions (14 Dec 2026, `ml/phone_label_eval.py`, `ml/out/phone_eval_509.txt`)
The 321 relabeled regions (three Antigravity agents, `ml/out/gemini_relabel_phone/labels_part1..3.jsonl`, one vote,
spot check of 4 images: `seen` matches) merged with the 188 recovered ones: 121 L2 positives, 6 nude.
Annoying covers at equal L2 recall (fair across calibrations; the app thresholds are v7's):

| model | L2 AUC | @90% | @95% | @100% |
|---|---|---|---|---|
| v7 (Large) | 0.947 | 13% | 23% | 47% |
| f1 (medium, bblr) | **0.958** | **9%** | **14%** | 57% |
| f2 (small, bblr) | 0.942 | 15% | 27% | 45% |
| f3 (small, bblr, online teacher) | 0.931 | 18% | 24% | 78% |
| ft7 (teacher) | 0.970 | 3% | 8% | 65% |

- No CIs yet (121 positives: AUC moves about +-0.02 by chance); a paired phone bootstrap is the next check.
- **f1 is the best student on the phone** (fewest annoying covers at 90-95% recall). **f3 is the worst**, although it
  was the best small model on dev: the online teacher may hurt exactly on phone-like views. D (online teacher) was
  also weak. Suspect: ft7 labels degraded augmented views (small, cut, blurred) badly, which the precomputed labels
  (teacher on the clean image) avoid. Check before more online-teacher runs: teacher on degraded views (PC).
- **Paired phone bootstrap** (`ml/phone_bootstrap.py`, 2000 resamples, `ml/out/phone_bootstrap_509.txt`), vs v7:
  f1 AUC +0.012 [-0.001, +0.024], ann@95 -0.089 [-0.187, +0.051]; f2 -0.005 [-0.017, +0.006]; f3 -0.015
  [-0.039, +0.006]; f3 - f2 -0.010 [-0.033, +0.010]; **ft7 +0.023 [+0.004, +0.042], ann@90 -0.097 [-0.207, -0.023]**.
  No student differs significantly from v7 on the phone (f1 is closest, f3 "worst" is not significant); only the
  teacher is clearly better. 121 positives are still too few to separate students.

### Teacher ft7 on the student's augmented views (14 Dec 2026, `ml/teacher_aug_check.py`, `ml/out/teacher_aug_check.txt`)
ft7 on clean images vs each train_student augmentation (2 draws each), scored against the clean image's true label.
AUC change vs clean [95% CI], and the share of positives scored < 0.5:

| view | feed dev L2 (214 pos) | pos < 0.5 | nudity dev (262 pos) | pos < 0.5 |
|---|---|---|---|---|
| clean | 0.983 | 4.7% | 0.963 | 5.7% |
| flip + colour jitter | +0.002 [-0.000, +0.005] | 4.2% | -0.002 [-0.007, +0.002] | 5.0% |
| downscale + JPEG | **-0.011 [-0.023, -0.002]** | 8.9% | **-0.021 [-0.032, -0.010]** | 10.3% |
| fake screen | -0.003 [-0.011, +0.003] | 5.1% | -0.009 [-0.019, +0.001] | 8.0% |
| fake UI (avatar, card, bars) | -0.005 [-0.014, +0.003] | 9.3% | **-0.034 [-0.051, -0.018]** | 11.8% |
| crop (60-100%) | -0.004 [-0.014, +0.004] | 7.0% | -0.004 [-0.015, +0.007] | 6.5% |
| deep zoom (2-25% area) | -0.144 * | 66.8% | -0.283 * | 84.4% |

- The teacher is robust to flips, jitter, crops and fake screens, but **on downscaled/JPEG and fake-UI views it misses
  about twice as many positives** (nudity 5.7% -> 10-12%). Those label-preserving views are exactly where the online
  teacher replaces a correct clean-image label with a worse one: the student learns "small compressed nude = not nude".
  Deep zoom: negatives stay negative (0-1.7% >= 0.5); positives drop, which is partly real (the skin is cut away).
- **Next recipe: online teacher only where the view can change the label** (crop, deep zoom); on label-preserving
  views (flip, jitter, downscale, JPEG, blur, fake screen, fake UI) keep the precomputed clean-image label.

### Full run f4: conv-medium + backbone LR x0.1 + consistent online teacher ft7 (14 Dec 2026)
`modesty-mv4m-full-bblr-online-r3`, 14 epochs, ~2.7 h T4. Final t_reveal/t_nude 0.975/0.972. **Best student so far.**
Paired bootstrap (`ml/out/paired_f4.txt`, 2000 resamples; positive = f4 better):
- Feed dev L2: vs f1 +0.013 [+0.004, +0.023]*, vs v7 +0.014 [+0.005, +0.025]*. L3/L4 also significant vs both.
- nudeall L1 (262 pos): vs v7 +0.034 [+0.015, +0.053]*, vs f1 +0.003 (n.s.).
- Phone 509 (`ml/out/phone_eval_509b.txt`, `phone_bootstrap_509b.txt`): L2 AUC 0.962, annoying covers at 90/95/100%
  recall 9%/12%/41% (v7 13%/23%/47%). **First student significantly better than v7 on the phone**: AUC +0.015
  [+0.003, +0.029]*, ann95 -0.116 [-0.241, -0.030]*. vs f1: +0.004 (n.s.).
- At the app thresholds (tuned for v7) f4 has L2 recall 82% vs 87%: calibration only; recalibrate before shipping.
- The online teacher helped medium (f4 vs f1 on feed L2 +0.013*) but not small (f3 vs f2 +0.008, borderline;
  phone f3 worst). Medium has the capacity to fit the noisier per-view labels; small does not.
  Still pending: the online-teacher-only-on-crops fix (teacher misses ~2x positives on down+JPEG / fake-UI views).

### Full run f5: conv-small + online teacher on cropped/zoomed views only (14 Dec 2026)
`modesty-mv4s-full-bblr-onlinecrop` (`--online-crops-only`: the teacher scores ~58% of the views, the crop before
fake screen/UI, downscale, JPEG and jitter; other views keep the precomputed labels). 14 epochs, ~580 s/epoch (f3 645).
Final t_reveal/t_nude 0.965/0.959. Paired (`ml/out/paired_f5.txt`, positive = f5 better):
- Feed L2: vs f2 +0.013 [+0.004, +0.023]*, vs f3 +0.005 n.s., vs v7 +0.003 n.s.
- nudeall L1: vs f3 -0.015 [-0.032, +0.001] (borderline worse), vs f2 -0.008, vs v7 -0.000.
- Phone 509 (`phone_eval_509d.txt`, `phone_bootstrap_509d.txt`): AUC 0.942 (f2 0.942, f3 0.932, v7 0.947, f4 0.962),
  annoying covers at 90/95/100% 14%/19%/47%. vs v7 -0.004 n.s.; vs f3 +0.011 n.s.
- **The fix did not lift conv-small.** Every conv-small recipe (f2, f3, f5) lands at v7's level; only conv-medium (f4)
  beats v7. f6 (f5 at 30 epochs) will tell whether small is capacity-bound or under-trained.

### Full run f6: f5 at 30 epochs (conv-small, online teacher on crops only; 14 Dec 2026)
`modesty-mv4s-30ep-bblr-onlinecrop`, ~4.7 h T4. The in-training test AUCs (0.961/0.964) and train loss (1.676 vs
f5 1.707) looked flat, **but the held-out sets moved**: (`ml/out/paired_f6.txt`, positive = f6 better)
- nudeall L1: vs f5 +0.017 [+0.004, +0.032]*, vs v7 +0.017 [+0.000, +0.033]*, vs f4 -0.016 [-0.033, -0.000]*.
- nudeall L2: vs f5 +0.036*, vs v7 +0.042*, vs f4 +0.025*.
- Feed L2: vs f5 -0.004, vs v7 -0.001 (n.s.), vs f4 -0.015 [-0.024, -0.006]*.
- Phone 509 (`phone_eval_509e.txt`, `phone_bootstrap_509e.txt`): AUC 0.957 (f5 0.942, v7 0.947, f4 0.962); annoying
  covers at 90/95/100% recall 11%/15%/30% (v7 13%/23%/47%, f4 9%/12%/41%). vs f5 +0.015 [+0.004, +0.025]*;
  vs v7 AUC +0.010 n.s., ann95 -0.083 [-0.210, -0.003]*.
- **Longer training helps conv-small** (my "capacity ceiling" call from the training curves was wrong). Small at 30
  epochs beats v7 on nudity and on the phone at 95% recall, but stays behind f4 (medium, 14 epochs) on feed L2 and
  nudity L1. Medium was not tried at 30 epochs.

### f6 thresholds for the app's combined rule (15 Dec 2026, `ml/calibrate_rule.py`, `ml/out/calib_rule_f6.txt`)
Grid search (0.05 steps) of (t_nude, t_strong, t_reveal, t_casual_at_l2) under the app's union rule (`why()`), on dev:
L1 recall = nudeall dev + feed dev nude (299 positives); L2 recall and annoying covers on phone (121 pos / 361
annoying) and feed dev (214 / 343). Chosen on the same rows it reports (optimistic, coarse grid on purpose).
- **The current sidecar misses nudity**: t_nude 0.40 gives L1 recall 88.6% (11% of nude photos uncovered at every
  sensitivity; relaxed keeps t_nude). f6 reaches 95.7% at 0.20 (phone non-nude covered 1.6%, feed annoying 4.1%),
  97.0% at 0.10 (4.0% / 12.0%); 98% only at 0.05 and 99% nowhere on the grid.
- App now: balanced (0.40, 0.65, 0.70, 0.85): L2 recall phone 77.7% / feed 85.5%, annoying 4.4% / 6.7%;
  strict: L1 93.6%, L2 88.4% / 91.6%, annoying 9.7% / 15.7%; relaxed: L2 62.8% / 79.4%, annoying 2.8% / 3.2%.
- Proposed (t_nude, t_strong, t_reveal, t_casual_at_l2):
  - strict (0.10, 0.45, 0.40, 0.70): L1 97.0%, L2 90.1% / 92.1%, annoying 11.1% / 18.4%.
  - balanced (0.20, 0.70, 0.55, 0.90): L1 95.7%, L2 85.1% / 90.2%, annoying 5.0% / 10.5%.
  - relaxed (0.20, 0.85, 0.75, 0.95): L1 95.7%, L2 71.1% / 85.0%, annoying 3.3% / 6.4%.
- Paid-launch targets (L1 >= 99%, L2 >= 97% at <= 10% annoying) are out of reach for f6: L2 97% costs ~20% / 31%.

### Shirtless men under f6's shipped thresholds (15 Dec 2026, cached `ml/out/calib_full_f6.npz`)
nude_test dev hard negatives, the app's `why()` rule, balanced (0.20, 0.70, 0.55, 0.90) vs the previous balanced
(0.40, 0.65, 0.70, 0.85); n = 87 shirtless men, Wilson 95% CI:
- Covered as nudity (L1): 33 (38%, 28-48%) at t_nude 0.20 vs 16 (18%, 12-28%) at 0.40. Bikini 39% / 25%, lingerie
  32% / 15% (n 61 / 65).
- Any cover per level, new / old: L2 61% / 48%, L3 63% / 52%, L4 70% / 62%. At L2, 20 more are covered by `reveal`
  (a women-only head) beyond nudity. `woman` >= 0.45 on 52% of them (median 0.48): the model often reads a bare male
  torso as a woman.
- Lowering t_nude to 0.20 bought L1 recall 88.6% -> 95.7% at the price of doubling shirtless-men nudity covers. Fix
  in data: the new Openverse `men_skin2` pack (below/RUNS.md), labeled, then the fast loop per group.

### Full run f7: conv-medium trained at 256 px, 30 epochs, online teacher on all views (15 Dec 2026)
`modesty-mv4m-30ep-bblr-online-256` (f4's recipe + `--size 256 --epochs 30`), ~5.3 h T4, 44 ms/region on the Redmi.
Evaluated at 256 (`ml/out/paired_f7.txt`, `phone_eval_509f.txt`, `phone_bootstrap_509f.txt`; positive = f7 better):
- vs f6 (small, 30 ep, 22 ms): feed L2 +0.006 n.s., feed L1 +0.003 n.s.; nudeall L1 -0.000, nudeall L2 -0.019
  [-0.040, +0.001]; phone AUC 0.959 vs 0.957 (+0.002 n.s.), annoying covers at 95% recall 15% vs 15%.
  **No difference anywhere, at twice the latency.**
- vs f4 (medium @320, 14 ep): feed L2 -0.009*, nudeall L1 -0.017*; phone -0.003 n.s. 256 costs accuracy that 30 epochs
  did not buy back.
- vs f4 evaluated at 256 without retraining: feed L2 -0.005, nudeall L1 -0.007 (both n.s.): training at 256 for 30
  epochs gave nothing over simply feeding f4 smaller input.
- vs v7: nudeall L2 +0.022*, phone ann95 15% vs 23%*.
- **Beta model: f6** (RUNS.md 14 Dec rule "f6 unless f7 clearly beats it").
- Note: the app thresholds in `modesty_320.json` changed on main since 14 Dec (sensitivity presets), so the "app thr"
  recall lines differ from earlier sections; the equal-recall columns are unaffected.

### Full run f8: f6 warm-start + 45k oi3/oi4 rows, 12 epochs (15-16 Dec 2026)
`modesty-mv4s-f6-oi34-12ep` (`--init` from `f6/out/best.pt`, +45,431 `oi3/oi4` teacher-labeled rows -> 248,766 total,
12 epochs x 60k, lr 1e-3, `--backbone-lr-mult 0.1`, `--online-crops-only`), 1.92 h T4.
Paired bootstrap (`ml/out/paired_f8.txt`, `phone_eval_509g.txt`, `phone_bootstrap_509g.txt`; positive = f8 better):
- vs f6 (small, 30 ep): feed dev L2 +0.004 [-0.000, +0.009] (L3/L4 +0.004, all n.s.); nudeall L1 +0.001 [-0.006, +0.007]
  (tie); **nudeall L2 -0.011 [-0.021, -0.002]\*** (L3 -0.013\*, L4 -0.014\*); phone 509 L2 AUC 0.953 vs 0.957
  (-0.004 [-0.011, +0.002] n.s.), annoying covers at 90/95/100% recall 10%/16%/50% vs f6 11%/15%/30% (ann95 +0.011 n.s.).
- vs f4 (medium @320, 14 ep): feed dev L2 -0.010\*, nudeall L1 -0.016\*.
- vs v7: nudeall L1 +0.018\*, nudeall L2 +0.030\*, phone ann95 16% vs 23% (-0.072\*).
- **Verdict: no gain over f6; f6 stays the beta model.** Adding 45k more generic Open Images soft-labeled rows
  (mostly dressed women) nudged feed dev slightly (+0.004 n.s.) at the cost of significantly weaker separation on
  hard negatives (`nudeall` L2/L3/L4) and no gain on the phone set. More generic OI rows are not the lever for `mv4s`.

### Teacher ft8: ft7 + Openverse hard-men packs (`men_skin2`, `men_dressed2` x3) + `fp_hard` (x2) (16 Dec 2026)
`nitayke/modesty-teacher-ft8` (`ml/kaggle_ft`, 5 epochs x 44,618 samples, 44 min T4; new dataset `nitayke/modesty-ft8-packs`
with 2,639 newly merged trusted Openverse rows, 628 boosted: `men_skin2` + `men_dressed2` x3, `fp_hard` x2).
- **Nudity (`nude_test` dev, 108 pos / 213 hard negatives, `ft_scores_e5.json`):**
  - Whole AUC **0.9655** (ft7 0.9566, ft3 0.9613); tiles AUC **0.9665** (ft7 0.9584, ft3 0.9656).
  - Hard negatives covered as nudity at 98% L1 recall (whole): **shirtless_men 13/87 (15%)** vs ft7 25/87 (29%) / ft3 30/87 (34%);
    **bikini 14/61 (23%)** vs ft7 21/61 (34%) / ft3 13/61 (21%); lingerie 20/65 (31%) vs ft7 22/65 (34%).
    Tiles @98%: shirtless_men 17/87 (20%) vs ft7 30/87 (34%).
- **Feed dev L2 (whole):** AUC 0.9831 (ft7 0.9832), **fp@95 4.8%** (ft7 7.1%, ft3 12.2%), fp@98 23.6% (ft7 25.9%).
- **Phone 509 (`ml/out/phone_eval_ft8.txt`, `phone_bootstrap_ft8.txt`):**
  - L2 AUC **0.973** vs ft7 0.970 (+0.003 [-0.007, +0.014]); annoying covers at 90/95/100% recall **4% / 4.4% / 59%**
    vs ft7 3% / 7.8% / 65% (ann95 -0.033 [-0.239, +0.025]).
  - At app thresholds: L2 recall 93% vs 90% (annoying 4% both), L3 recall 86% vs 82% (no-woman 2%), L4 recall 94.4% vs 92.1%,
    non-nude over nude threshold **0%** (ft7 1%).
- **Verdict: `ft8` is the new best teacher.** Cuts shirtless-men nudity false covers in half while beating both `ft7` and `ft3`
  on nudity AUC, feed L2 fp@95, and phone L2 annoying covers @95%. Next (when GPU quota resets): distill the next student
  (`conv-small` 30 ep and/or `conv-medium` 30 ep) from `ft8` instead of `ft7`.

### Full run f9 on Modal L4: conv-small 30 ep with ft8 online on crops + ft7 precomputed on uncropped (16 Dec 2026)
`ml/modal_train.py` (`f9_mv4s_ft8_30ep`, NVIDIA L4): **249 s/epoch** (2.27x faster than Kaggle T4's 580 s), total
7,610 s (**2.11 h**, ~\$2.10 of the \$30/month free Starter credit). Data: `soft_labels_big.json` (ft7) + `ft8_packs`
(2,639 rows, 628 boosted x3), `--teacher ft8 --online-crops-only`.
Paired bootstrap (`ml/out/paired_f9.txt`, `phone_eval_509h.txt`, `phone_bootstrap_509h.txt`, `f9_men_check.txt`; positive = f9 better):
- vs f6: feed dev L2 +0.001 n.s. (L4 +0.007 n.s.); **nudeall L1 -0.019 [-0.035, -0.002]\***, **nudeall L2 -0.050\***;
  **phone 509 L2 AUC 0.942 vs 0.957 (-0.015 [-0.028, -0.004]\*)**, annoying covers @90/95/100% 14%/20%/48% vs f6 11%/15%/30%.
  Notably, phone whole-region recall matched f6 (88% = 22/25) while **cut-off recall dropped 84% -> 72% (69/96)**.
- `nude_test` dev hard negatives: L1 AUC 0.907 vs f6 0.912; @95% L1 recall shirtless_men 47% vs f6 33%, @98% L1 recall
  shirtless_men 55% vs f6 75% (bikini 56% vs 72%, lingerie 35% vs 69%).
- **Root cause & lesson:** `--online-crops-only` mixed **two different teachers** (`ft7` precomputed on ~42% uncropped
  views, `ft8` online on ~58% cropped views), creating inconsistent whole-vs-crop targets (explaining the cut-off drop
  and `nudeall` regression). **f6 stays the beta model.** Fix before the next `ft8` student: either run `ft8` online on
  100% of clean views (`--online-clean`, ~+15 min on L4) or relabel `soft_labels_big.json` once with `ft8` (~15 min on L4).

### Full run f10 on Modal L4: conv-small 30 ep, 100% ft8 (`soft_labels_ft8.json` + online ft8) + `ext_explicit_train` (16 Dec 2026)
`ml/modal_train.py` (`f10_mv4s_ft8_clean_30ep`, NVIDIA L4): 246 s/epoch, 7,585 s (**2.11 h**, ~\$2.05; relabeling 205,974
rows with `ft8` took 7.5 min, ~\$0.12). Data: `soft_labels_ft8.json` (100% `ft8`, incl. `ft8_packs`) + 833 trusted
`ext_explicit_train` rows (0 test overlap), `--teacher ft8 --online-crops-only`, `boost=1.0`. Final loss 1.432 (f6 1.676).
Paired bootstrap (`ml/out/paired_f10.txt`, `phone_eval_509i.txt`, `phone_bootstrap_509i.txt`, `f10_men_check.txt`; positive = f10 better):
- **Nudity (`nudeall` dev, 262 pos): massive breakthrough — beats EVERY previous student including `f4` (medium)!**
  - vs f6: **L1 +0.040 [+0.024, +0.057]\*** (fpr95 -15.6%, fpr98 -19.0%), **L2 +0.056 [+0.030, +0.082]\*** (fpr95 -15.2%\*, fpr98 -11.4%\*), L3 +0.059\*, L4 +0.063\*.
  - vs f4 (medium, 3x slower): **L1 +0.024 [+0.008, +0.040]\***, **L2 +0.081 [+0.055, +0.107]\*** (fpr95 -9.7%\*).
  - vs v7: **L1 +0.058 [+0.036, +0.079]\*** (fpr95 -31.6%\*), **L2 +0.097 [+0.069, +0.128]\***.
- **`nude_test` dev hard negatives (`f10_men_check.txt`):** L1 AUC **0.9453** (f6 0.9122).
  - @95% L1 recall (thr 0.150): **shirtless_men 16/87 (18%)** vs f6 29/87 (33%); **bikini 15/61 (25%)** vs 33%; **lingerie 10/65 (15%)** vs 28%; `explicit_dev` recall **94.8%** (f6 92.9%).
  - @98% L1 recall (thr 0.026): **shirtless_men 35/87 (40%)** vs f6 65/87 (75%); **bikini 29/61 (48%)** vs 72%; **lingerie 28/65 (43%)** vs 69%.
  - Shirtless men read as woman (`>=0.45`): **40.2%** vs f6 51.7%; `reveal>=0.55`: **33.3%** vs 43.7%.
- **Feed dev:** vs f6 L2 +0.004, L3 +0.004, L4 +0.008 (all n.s.; L1 -0.010 n.s., 37 pos); vs v7 L4 +0.015\*.
- **Phone 509:** L2 AUC 0.947 vs f6 0.957 (-0.010 [-0.021, +0.001], n.s.); annoying covers @90/95/100% **9.4% / 22% / 55%**
  vs f6 10.5% / 15% / 30% (ann90 -0.011 n.s., ann95 +0.075 n.s.); **L4 recall 89.1% (237/266)** at 15% no-woman (best of all students);
  non-nude over nude thr **1%** (f6 2%).
- **Verdict:** Confirms the `f9` diagnosis 100% (making `ft8` consistent across 100% of views gave a huge +0.040\* L1 jump and halved shirtless-men/lingerie false covers at 95% recall). Strong new beta candidate over `f6` (needs recalibration via `calibrate_rule.py` before export). Next: `conv-medium` 30 ep with the same clean `ft8` recipe on Modal L4 (~3 h, ~\$3).

### Full run f11 on Modal L4: conv-medium 30 ep, 100% ft8 + `ext_explicit_train` + EMA 0.998 (17 Dec 2026)
`ml/modal_train.py` (`f11_mv4m_ft8_clean_30ep_ema`, NVIDIA L4): ~255 s/epoch, 7,901 s (**2.19 h**, ~\$2.15). Exact `f10` recipe (`soft_labels_ft8.json` + online `ft8` on crops + 833 `ext_explicit_train`, `boost=1.0`, `lr=3e-3`, `backbone_lr_mult=0.1`) with `--arch mv4m --ema 0.998`. `train_student.py` saved separate `best_raw.pt` (ep 28, score 0.9741) and `best_ema.pt` (ep 26, score 0.9744; final loss 1.389 vs `f10` 1.432), isolating backbone (`raw` vs `f10`) and EMA (`ema` vs `raw`) in one run.
Paired bootstrap (`ml/out/paired_f11.txt`, `phone_eval_509j.txt`, `phone_bootstrap_509j_vs_{f10,raw}.txt`, `f11_men_check.txt`):
- **Backbone effect alone (`f11_raw` vs `f10`):**
  - **Phone 509:** L2 AUC **0.965 vs 0.947 (+0.017 [+0.008, +0.028]\*)**; annoying covers @90/95% **6.9% / 13.0%** vs 9.4% / 22.4%; L4 recall **91.0%** (242/266) at 15% no-woman.
  - **Feed dev:** L2 **+0.010 [+0.003, +0.019]\*** (`fpr95` -15.9%\*), L3 **+0.009 [+0.001, +0.017]\***, L1 +0.008 n.s.
  - **Nudity (`nudeall` dev, 262 pos):** L1 +0.008 [-0.002, +0.020] n.s. (`nude_test` AUC 0.9536 vs 0.9453; shirtless_men @95% L1 15% vs 18%).
- **EMA effect alone (`f11_ema` vs `f11_raw`, same run):**
  - **Phone 509:** L2 AUC **0.968 vs 0.965 (+0.003 [-0.001, +0.007])**; annoying @90/95% **6.1% / 10.5%** vs 6.9% / 13.0%; non-nude over nude thr **1%** vs 2%; L3 no-woman **2%** vs 4%.
  - **Nudity (`nudeall` dev):** L1 +0.002 n.s. (`nude_test` AUC **0.9575** vs 0.9536), **L2 +0.011\*, L3 +0.010\*, L4 +0.011\*** (all significant); shirtless_men @95% L1 **9% (8/87)** vs 15%, @98% **33%** vs 43%; lingerie @98% **37%** vs 45%.
  - **Feed dev:** tie (±0.001 n.s.). **Verdict on EMA:** consistent win with zero regressions; keep `--ema 0.998` on by default.
- **`f11_ema` overall (new best student ever, beats both `f10` and `f4`):**
  - vs `f10`: **Phone 509 L2 +0.020 [+0.011, +0.031]\***, **ann95 -11.9% [-17.9%, -0.6%]\*** (10.5% vs 22.4%); **Feed L2 +0.009\***; **Nudeall L1 +0.011 [+0.001, +0.021]\***.
  - vs `f4` (previous best `mv4m`): **Nudeall L1 +0.034\*, L2 +0.061\*, L3 +0.065\*, L4 +0.073\***; Phone L2 AUC 0.968 vs 0.962 (ann90/95 6.1%/10.5% vs 9.4%/11.6%); Feed L2/L3/L4 tie.
  - **`nude_test` dev hard negatives (`f11_men_check.txt`):** L1 AUC **0.9575** (`ft8` teacher 0.9655); @95% L1 recall (thr 0.196): **shirtless_men 8/87 (9%)**, bikini 14/61 (23%), lingerie 9/65 (14%), `explicit_dev` recall **96.1%**; @98% L1 recall (thr 0.047): **shirtless_men 29/87 (33%)**, bikini 25/61 (41%), lingerie 24/65 (37%), `explicit_dev` recall **96.8%**.
  - Trade-off: `mv4m` @320 is 70 ms/region on Redmi 13 GPU (513 ms for a 3x3 grid) vs 22 ms for `f10` (`mv4s`). Candidate for shipping (after `calibrate_rule.py` + `bench_phone.sh`) or evaluating `@256` (44 ms) / `f10` -> `f11_ema` cascade.

### `f11_ema` @256, `f10 -> f11_ema` cascade, `t_strong` separation, and live Redmi 13 test (17 Dec 2026)
- **`f11_ema` @256 (no retraining, `ml/out/f11_256_and_cascade.txt`):** Phone 509 L2 AUC **0.9678** (= @320 0.9676), ann@90/95/100 **5.8% / 9.4% / 36.3%** (beats @320 6.1%/10.5%/47.6%); `nude_test` AUC 0.9554 (@98% shirtless_men 28% vs 33%); feed dev L2 drops 0.9731 -> 0.9643.
- **Cascade `f10@320 -> f11_ema@320` (gray band `[0.08, 0.85]`):** escalates 28.1% of regions (est. 50.7 ms CPU / 41.6 ms GPU); phone ann@90/95 **6.1% / 10.2%**; `nude_test` AUC 0.9556 (@95% shirtless_men 6%, @98% 32%).
- **`t_strong` vs `shoulders_only` on phone 509 (68 strong, 53 shoulders-only, 361 annoying):**
  - `f10`: `AUC_strong` 0.9246, @95% strong recall ann 17.7% / sh 85%, @98% ann 30.7%.
  - `f11_ema @320`: `AUC_strong` **0.9480**, @90/95/98% ann **6.6% / 8.0% / 10.0%** (sh 68% / 77% / 81%).
  - `f11_ema @256`: `AUC_strong` 0.9387, @90/95/98% ann 7.5% / 9.7% / 19.9% (sh 74% / 79% / 91%).
  - `ft8` teacher: `AUC_strong` 0.9415, `AUC_strong_vs_sh` 0.8081, @90/95% ann 7.8% / 9.7%, sh 68% / 72%.
- **Live Redmi 13 test of `f11_ema @256` (`40e91c7`, `e751313`, `7226543`, `497920b`):**
  - **GPU (`useGpu = true`):** 46–56 ms/region (b4 ~180 ms), causes noticeable scroll jank on Redmi 13.
  - **CPU XNNPACK 2t + `THREAD_PRIORITY_BACKGROUND`:** eliminates scroll jank completely, but `BACKGROUND` cgroup throttles inference to 250–400 ms/region (3 regions ~1.0–1.3 s).
  - **CPU XNNPACK 4t + `THREAD_PRIORITY_LESS_FAVORABLE` + LiteRT `1.4.2`:** still **240–280 ms/region** during real Facebook scrolling (Facebook occupies the 2 big cores; 8.5M-param `mv4m` is too heavy for the little cores).
  - **Verdict: `conv-medium` is ruled out as the primary on-device model for Redmi 13.** Ship `conv-small` (`mv4s`) on CPU XNNPACK 4t (`LESS_FAVORABLE`); keep `f11_ema` only as a benchmark / teacher assistant.

### Teacher `ft9` on Modal L4: `ft8` + `t_strong` shoulders-only hard-negative weighting (17 Dec 2026)
`ml/modal_train.py::train_teacher_gpu` (NVIDIA L4, 21.4 min, ~\$0.30, `/data/packs/ft9/ft_last.pt`): exact `ft8` data (44,618 hard-labeled rows, 1,588 `shoulders_only` rows where `t_reveal=1` & `t_strong=0`), with `strong_sh_neg_weight=5.0` on `t_strong` loss and `sh_sample_boost=1.5`.
- **`nude_test` dev:** **0.968** (new record; `ft8` 0.966). Feed L2: 0.982 (`ft8` 0.983).
- **Phone 509 `t_strong` vs `shoulders_only`:** `AUC_strong_vs_sh` jumped **0.8081 -> 0.8496 (+0.042)**; @90% strong recall shoulders-only covers dropped **68% -> 49%** (`AUC_strong` 0.9424 vs `ft8` 0.9415; at 95–98% recall, strong scores compress to 0.01–0.03 so ann@95 is 21.1% vs `ft8` 9.7%).
- **Developer's 9 live FP reports (`ml/data/collector/dev_1648e67e/`, WhatsApp + Facebook):** `ft9` clears **8 of 9** to `t_strong <= 0.10` (including the bride-behind-green-glass `c7ea` where `f11_ema` scored 0.64 -> `0.10`, empty beach `bbbf` -> `0.06`, beach runner `616b` -> `0.03`).
- Next: distilling **`f12`** (`mv4s` 30 ep + `--ema 0.998`, 100% `ft9` via `soft_labels_ft9.json`, running on Modal L4).

### Full run f12 on Modal L4: conv-small 30 ep, 100% ft9 + `ext_explicit_train` + EMA 0.998 (18 Dec 2026)
`ml/modal_train.py` (`f12_mv4s_ft9_clean_30ep_ema`, NVIDIA L4): 7,779 s (**2.16 h**, ~\$2.10 + 7.6 min relabel `soft_labels_ft9.json`). Exact `f10` recipe (`mv4s` 30 ep, `lr=3e-3`, `backbone_lr_mult=0.1`, `boost=1.0`, `--online-crops-only`) with `ft9` + `--ema 0.998` (separate `best_raw.pt` and `best_ema.pt`). Eval: `ml/out/eval_f12_all.txt`.
- **vs `f10` (`mv4s` from `ft8`, no EMA): `f12` loses on phone `t_strong` and `nude_test` hard negatives — `f10` stays the shipped `mv4s` model.**
  - **Phone 509 L2:** `f10` **0.9472** vs `f12_raw` 0.9456 (-0.002 n.s.; ann@95 17.7% vs 22.4%) vs `f12_ema` 0.9392 (-0.008 n.s.; ann@95 23.0%).
  - **Phone 509 `t_strong`:** `f10` **0.9246** (`ann@95%` 17.7%, `sh` 85%) vs `f12_raw` 0.9105 (`ann@95%` 24.4%, `sh` 92%) vs `f12_ema` 0.9038 (`ann@95%` 33.8%). `ft9`'s compressed `t_strong` probabilities (`thr@95% = 0.03`) did not transfer cleanly to `mv4s`.
  - **`nude_test` dev hard negatives:** `f10` **0.9453** (@95% shirtless_men **18%**, bikini 25%, lingerie 15%, `explicit_dev` 94.8%) vs `f12_raw` 0.9322 (@95% shirtless_men 36%, bikini 34%, lingerie 29%, `explicit_dev` 97.4%) vs `f12_ema` 0.9259 (@95% shirtless_men 41%).
  - **Feed dev:** `f12_raw` vs `f10` L2/L3/L4 -0.006..-0.008 (n.s.); `nudeall` dev: L1 +0.002 n.s., L2 +0.069\*.
  - **EMA on `mv4s` (`f12_ema` vs `f12_raw`):** unlike `mv4m` (`f11`), EMA 0.998 **hurt `mv4s`** (`nudeall` L1 -0.007\*, L2 -0.018\*; phone L2 0.939 vs 0.946 n.s.).
- **Verdict:** **`f10` remains our best `conv-small` model.** Next levers for a fast phone model: (1) phone CPU speed check of `HGNetV2-B0` (3.9M params, top probe), (2) Teacher-Assistant distillation (`f11_ema` -> `mv4s`) + feature distillation, (3) real collector `FP/FN` + routine screens from `spike`.

### Full run f13 on Modal L4: conv-small 30 ep, TA `f11_ema` + `ft8` + online Feature Distillation + EMA 0.998 (18 Dec 2026)
`ml/modal_train.py` (`f13_mv4s_ta_f11_ft8_30ep`, NVIDIA L4): 7,545 s (**2.10 h**, ~\$2.05). `mv4s` 30 ep, `lr=3e-3`, `backbone_lr_mult=0.1`, `boost=3.0`, `--online-crops-only` with `ft8` + CNN Teacher Assistant `f11_ema` (`--ta-alpha 0.5`, `--ta-feat-weight 0.5` cosine alignment on 1920-d pooled features) + `--ema 0.998` (commit `f0e395b`). Eval: `ml/out/eval_f13_all.txt`.
- **New best `conv-small` model (`f13_ema`) — beats `f10` across every set at identical 2.5M-param latency, and closes most of the gap to `f11_ema` (`conv-medium`, 9.2M):**
  - **Phone 509 `t_strong` (new L2 rule):** `f13_ema` **0.9395** (`+0.015` vs `f10` 0.9246, only `-0.008` behind `f11_ema` 0.9480), `AUC_vs_sh` **0.7994** (beats both `f10` 0.7689 and `f11_ema` 0.7786!), `@90%`: `ann 7.2%` / `sh 60%` (`f10` 10.5% / 74%), `@95%`: **`ann 11.1%`** / `sh 75%` (`f10` 17.7% / 85% — **-37% fewer annoying covers**).
  - **Phone 509 L2 (`max(reveal, nude)`):** `f13_ema` **0.9532** (`f10` 0.9472), `ann@90/95/100` = **8.0% / 17.7% / 39.9%** (`f10` 9.4% / 22.4% / 54.3%; beats `f11_ema` at 100% recall 47.6%).
  - **Feed dev paired bootstrap (`f13_ema - f10`):** L1 **+0.011 [+0.000, +0.025]\*** (`fpr95 -21.3 pts`), L2 `+0.006` (`fpr95 -8.5 pts`), L3 `+0.006`, L4 `+0.004`. Statistically indistinguishable from `f11_ema` (`conv-medium`) on all 4 levels (`+0.002 / -0.003 / -0.002 / -0.000`).
  - **`nude_test` + `explicit` dev:** `f13_ema` AUC **0.9458** (`f10` 0.9453), `@98%` recall: shirtless_men **24%** (`f10` 40%), bikini **30%** (`f10` 48%), lingerie **29%** (`f10` 43%), `explicit_dev` **96.8%** (`f10` 96.8%; `@95%` `exp` 96.8% vs `f10` 94.8%). `nudeall` dev L2: `+0.017` vs `f10`, **+0.037\*** vs `f11_ema`.
  - **EMA on `mv4s` with TA+FD (`f13_ema` vs `f13_raw`):** unlike `f12`, EMA **significantly helped** on Phone L2 (`+0.005*`), Phone `t_strong` (`+0.012*`), and `nudeall` L2 (`+0.013*`).
- **Export & calibration (18 Dec 2026):** exported `f13_ema` to `apps/android-spike/app/src/main/assets/modesty_320.tflite` (3,444 KB, `max |tflite - torch| = 0.0039`) and calibrated `modesty_320.json` for the new L2 rule `(t_nude >= tn) OR (t_woman >= 0.40 && t_strong >= ts)`: `balanced` (`tn=0.12, ts=0.35` -> L1 96.7%, new-L2 82.4%, ann 5.8%), `strict` (`tn=0.08, ts=0.25` -> L1 97.3%, new-L2 91.2%, ann 8.0%), `relaxed` (`tn=0.20, ts=0.60` -> L1 95.0%, new-L2 64.7%, ann 2.8%). Not yet installed on phone (waiting for overnight battery test on `f10` to finish).

### Cascade small -> medium on the phone set, simulated (14 Dec 2026, `ml/out/phone_scores_509e.npz`)
f6 (small, 22 ms) scores every region; regions at or above a low cutoff go to f4 (medium @320, 70 ms), whose score
decides. Cutoff = f6's lowest L2-positive score **on this same set** (optimistic: no positive is lost by construction).
- Escalated 50% of regions, mean ~57 ms/region; L2 AUC 0.964; annoying covers at 90/95/100% recall 9%/11%/27%
  (f4 alone 9%/12%/41%, f6 alone 11%/15%/30%). Worst case, a 9-photo grid all escalated: 9 x 92 ms = 0.83 s.
- A cutoff that lets small drop 2% of positives escalates 41% but loses 3 positives (recall can no longer reach 100%).
- Verdict: about medium-@320 quality at ~57 ms mean. Only worth it if f7 (medium @256, 44 ms, one model) falls short.

### f4 at lower input sizes, no retraining (14 Dec 2026, env SIZE / `@256` in the eval scripts)
The 320-trained f4 fed 256 or 224 px letterboxed input on the PC (`ml/out/paired_f4_res.txt`, `phone_eval_509c.txt`,
`phone_bootstrap_509c.txt`; positive = the low-res f4 better). Phone latency of conv-medium: 70 ms @320, 44 ms @256.
- **256**: feed L2 vs v7 +0.010 [+0.001, +0.021]*, nudeall L1 vs v7 +0.024 [+0.004, +0.043]*. Cost vs f4@320:
  L2 -0.004 (n.s.), nudeall L1 -0.009 [-0.020, +0.000]. Phone L2 AUC 0.954 (v7 0.947, f4@320 0.962): vs v7 +0.007 n.s.;
  annoying covers at 90/95/100% recall 8%/19%/64%.
- **224**: feed L2 vs v7 +0.008 n.s., feed L1 vs f4@320 -0.007*; nudeall L1 vs v7 +0.022*. Phone AUC 0.942, below v7.
- Without any training at 256, f4 still beats v7 on the dev sets; a run trained at 256 should recover part of the gap
  to f4@320. 224 loses too much on the phone. Next: f4's recipe trained at SIZE=256.
- **f6@320 vs f4@256 directly** (`ml/out/paired_f6_f4_256.txt`, positive = f6 better): nudeall L1 -0.007 [-0.023, +0.009]
  (n.s.), nudeall L2 +0.026*; feed L2 -0.011 [-0.021, -0.003]*, feed L1 -0.002 n.s.; phone L2 AUC 0.957 vs 0.954, annoying
  @95/100% 15%/30% vs 19%/64%. A near tie on accuracy (each wins one L2 set, nudity equal) at half the phone cost for f6
  (22 vs 44 ms per region on the GPU).

### Frozen-feature probe: pretrained backbones on level 2 (13 Dec 2026, `ml/backbone_probe.py`, PC CPU)
Each backbone frozen at its public pretrained weights; last feature map mean (+ max) pooled; standardized L2 logistic
probe on L2 = max(t_reveal, t_nude), 8,000 `build()` rows (4,000 pos, seed 0); scored on feed_test dev (566 rows,
214 pos, the kernel dev). Input 320 letterbox unless noted. Log: `ml/out/backbone_probe.log`.

| backbone (weights) | params | L2 AUC [95% CI] | vs mv3l (paired bootstrap) | FPR@95 | FPR@98 |
|---|---|---|---|---|---|
| MobileNetV3 Large (torchvision V2, v7's init) | 3.0M | 0.917 [0.890-0.940] | — | 36% | 55% |
| same at 224 | 3.0M | 0.895 | **-0.023 [-0.039, -0.007]** | 45% | 63% |
| MobileNetV4 conv-small (timm default, v8/C) | 2.5M | 0.915 | -0.002 [-0.022, +0.019] | 41% | 58% |
| MobileNetV4 conv-medium (timm default, D) | 8.4M | 0.918 | +0.000 [-0.021, +0.021] | 44% | 67% |
| MobileNetV4 conv-medium in12k r384 (M2's init) | 8.4M | 0.928 | +0.010 [-0.008, +0.029] | 33% | 44% |
| PP-LCNetV2 base (ssld) | 5.4M | 0.928 | +0.011 [-0.007, +0.029] | 39% | 61% |
| PP-HGNetV2-B0 (ssld stage2) | 3.9M | **0.932** | +0.015 [-0.002, +0.033] | 31% | **34%** |
| RepViT-M0.9 (dist 450e) | 4.7M | 0.923 (mean only 0.931) | +0.005 [-0.014, +0.025] | 46% | 54% |
| EfficientViT-M2 (224) | 4.0M | 0.861 | **-0.056 [-0.083, -0.030]** | 57% | 71% |
| StarNet-S2 | 3.4M | 0.897 | -0.020 [-0.042, +0.001] | 53% | 64% |
| TinyCLIP ViT-8M/16 (224; CLS token 0.925) | 8.1M | 0.898 | -0.020 [-0.045, +0.005] | 47% | 72% |

- **MobileNetV4's pretrained features are as good as MobileNetV3 Large's** (small -0.002, medium +0.000). So V4's
  training loss (-0.013 after fine-tuning; 0.84-0.86 vs 0.92 after epoch 1, i.e. below what a frozen probe already gets)
  comes from fine-tuning damaging the features, i.e. the recipe (one high lr for all layers), not the starting weights.
  Supports M1 (10x lower backbone lr). The in12k weights (M2) are slightly better frozen, not significantly.
- No candidate beats v3-Large significantly. HGNetV2-B0 is the best (0.932, FPR@98 34% vs 55%, CI just touches 0) at
  3.9M params: the one worth a phone speed check. TinyCLIP's text-image pretraining does not help here; EfficientViT-M2
  is clearly worse.
- 224 input loses -0.023 frozen for v3-Large: a warning for the planned 224 run (fine-tuning may recover some of it).
- The 80-image smoke run of the same script had RepViT/TinyCLIP/StarNet far ahead and V4 > V3: that was noise.
- Limits: frozen probe != fine-tuned model; FPR@98 rests on ~4 positives at 214 pos (noisy). PC CPU ms are not phone ms.

### HGNetV2-B0 phone speed (18 Dec 2026, `ml/bench_arch.py`, Redmi 13, 40 runs, 26% battery, 30-31 C)
Untrained exports (random weights, v7 head, 15 outputs, ReLU6 acts, FP32 graph; GPU runs it in FP16), 320 letterbox,
TFLite `benchmark_model`. Raw logs: `apps/android-spike/tools/build/bench_arch/` (gitignored). `mv4s` is the shipped
backbone; the same export recipe gave the v7 Large row of the 11 Dec table above.

| model (backbone params) | GPU b1 | GPU b9 (per image) | XNNPACK 4t b1 | XNNPACK 4t b9 (per image) |
|---|---|---|---|---|
| `mv4s` conv-small (2.5M) | **21.6** | **139 (15.5)** | **21.9** | **191 (21.3)** |
| HGNetV2-B0 (3.9M) | 32.9 | 219 (24.3) | 38.5 | 372 (41.3) |

- **HGNetV2-B0 is 1.5x slower than `mv4s` on the GPU and 1.75-1.95x slower on the CPU XNNPACK path** (the one the app uses),
  about the same cost as v7 Large (30.1 / 42.3 ms b1, 11 Dec). All ops run on the GPU (66 of 66), no RELU_0_TO_1.
- Export needed a fix: timm's stem `F.pad(x, (0, 1, 0, 1))` breaks onnx2tf (Concat shape mismatch); `bench_arch.py`
  writes it as `cat` with zeros (same math). A real HGNetV2 student must export the same way.
- **PP-LCNetV2 base (5.4M)** and **RepViT-M0.9 (4.7M)**, same recipe, same day (phone on charger, 35 C; `mv4s` re-measured 23.2 GPU / 21.7 CPU, same as before):

| model | GPU b1 | GPU b9 (per image) | XNNPACK 4t b1 | XNNPACK 4t b9 (per image) |
|---|---|---|---|---|
| PP-LCNetV2 base | 59.7 | 403 (44.7) | 86.1 | 871 (96.8) |
| RepViT-M0.9 (GELU as `x*sigmoid(1.702x)`) | 77.9 | 538 (59.8) | 109.0 | 1129 (125.5) |

  2.6-4x (LCNetV2) and 3.5-5x (RepViT) slower than `mv4s`. RepViT's exact GELU exports as `FlexErf`, which the app's
  LiteRT cannot run, so a RepViT student would need the sigmoid GELU (`GELU_APPROX=1` in `bench_arch.py`) and a
  retrain. Both are out for speed.
- Verdict: **no speed gain, so it does not help the scroll cost** (TODO: ~225 ms classify per scan). Its probe edge (+0.015,
  CI touches 0) is not worth a ~1.8x slower model. Not launching a training run.

## Are v7's misses small? (TODO task 9, 13 Dec 2026, `ml/miss_size.py`)
v7 (installed, app thresholds from `modesty_320.json`), all on dev.
- **Phone set, level 2:** 107 positives after the Copilot merge, 23 missed (78.5%). But 19 of the 23 misses are
  Copilot rows, and on viewing most of them the label does not describe the image at all (e.g. `instagram_web3_s18_0073`
  is a forehead close-up labeled "crop top exposes belly"; `instagram_web3_s5_0134` is a table of actors' heights labeled
  "bare shoulder"; `facebook2_s12_0011` is a "+" button labeled "white camisole"). **So the Copilot labels of rows
  158-321 are not trustworthy either**, despite its "re-viewed one by one" claim (ids and labels look shifted).
- On the 188 trusted (pre-12-Dec) rows only: 38 L2 positives, 4 missed (89.5%): a spaghetti-strap top (20.7% of the
  screen), a sheer crystal bodice (30.4%), a mini skirt with bare thighs (80.2%) and a white tank top (6.2%).
  **Three of four misses are big regions, not small ones**: on this set the misses cannot be excused by size.
  Median region area: all positives 9.9% of the screen, misses 8.0% (Copilot rows included).
- **Nudity (L1) by layout** (`nude_screen_test` dev, the whole 720 px layout classified as ONE region, t_nude 0.3):
  clean photo 94% (102/108) | post 100% | grid2 71% | article 57% | grid3 47%. When the nude photo is a small part of
  the classified region (a 3x3 grid tile, a photo inside article text) v7 misses half of them, e.g. a nude figure in one
  tile of a 3x3 grid scored 0.01. These are visible thumbnails on a real phone, so they cannot be dropped from the
  target; the fix is cutting the region to the photo (PhotoRegions / cell map), as "object size in the model input is
  what matters" says. The hr screens with photo boxes (`nude_screen_test_hr`), which would measure the app's real crops,
  are no longer on disk.
- Scores: `ml/out/miss_size_v7.jsonl` (+ contact sheet `.jpg`), `ml/out/miss_size_v7_nude_layouts.json`.
- **Update, same day, after removing ALL Copilot phone labels** (188 trusted regions, 38 L2 pos, `phone_label_eval.py`):
  v7 at the app thresholds: L2 recall 89% (34/38; Wilson 95% CI ~76-96%) with 15% annoying covers; L3 recall 89%,
  covers on no-woman 9%; L4 recall 100% (98/98). At equal L2 recall, annoying covers 23% (90%) / 28% (95%) / 40% (100%).
  The 4 misses by eye: the REGIONS are not small (median 25.5% of the screen vs 14.7% for all positives), but the
  EXPOSURE inside them is: a white tank top showing only the tops of the shoulders (6.2%), a strap top where the straps
  are barely visible under the face (20.7%), small full-body women in a full-screen TikTok frame, mini skirt (80.2%),
  and one real hard case, a sheer crystal bodice close-up with no face (30.4%). So "small" here means a small exposed
  area or small people inside a big region (the same lesson as nudity), not a small region; three of the four are
  borderline level-2 calls (shoulder tops). 38 positives are far too few to set targets on.

## Cell map v2 on the MobileViews test set (13 Dec 2026, `cellmap.py --part mvtest`)
- **The set:** 300 MobileViews screens (1080x2340, robot-driven app screens, 600+ apps), boxes by Antigravity
  (`ml/out/gemini_cells_mv/labels_checked.jsonl`): it checked Copilot's 240 (110 kept, 130 fixed: Copilot's boxes were
  wrong on more than half) and drew the last 60; 228 zoom views were saved, so it did look. A 12-screen sample with the
  boxes drawn matched every `seen` line and looked right (two debatable calls: an illustrated ad banner as a photo, an
  app icon left out). 643 photos >= 128 px, 47 avatars. **Test only:** `list_rows("train")` skips these screens in
  `--extra` dirs. cellmap_mv trained on their automatic boxes, so it is not clean here; v2 (no MobileViews) is.
- **Black band fix (same day):** 273 of the 300 screens have a pure-black band under the nav bar (median 420 px)
  that the phone never shows, and v2 marked it as photo. `list_rows("mvtest")` now adds it to ignore and
  `regions` trims it from the content box. Numbers below are after the fix (before it, extra area at 0.2 read 28.7%).
- **Cells:** v2 AUC 0.952 [0.937-0.962] vs PhotoRegions colour rules 0.863 [0.841-0.878].
- **Whole PhotoRegions pipeline** (content < 50% covered = missed photo; extra = non-photo screen area covered):

  | finder | missed photos | extra area | regions/screen |
  |---|---|---|---|
  | colour rules | 6.8% | 14.9% | 3.2 |
  | v2 @ 0.5 | 8.4% | 13.5% | 3.6 |
  | v2 @ 0.3 | 5.6% | 18.9% | 4.5 |
  | **v2 @ 0.2 (app)** | **4.5%** | **23.7%** | 5.2 |
  | v2 @ 0.1 | 3.0% | 32.2% | 6.4 |
  | v2 @ 0.022 (dev 97%) | 0.2% (1) | 46.1% | 9.8 |

  For comparison, the web test at 0.2: 3.5% missed (13 of 370), 10.5% extra. **On app screens v2 covers about twice
  as much non-photo area as on web pages**: that is the gap the user feels.
- **Where the extra area comes from** (per-screen false cells at 0.2, worst 12 viewed): full-screen colourful or
  gradient backgrounds (radio apps, splash screens), illustrated screens (cartoon avatars, calendar art) and the black
  band. Misses at 0.2 are small thumbnails in rows (135-170 px: employee avatars, food category tiles, album art),
  the same ones the cell-level eval misses, so it is the cell map and not the region building.
- **No clean public alternative found (13 Dec):** Google Screen Annotation (Rico, CC-BY-4.0) marks logos, icons, a
  colour picker and banners as IMAGE and misses some photos, on 2016-17 screens at 540 x 960; AMEX (CC-BY-4.0) boxes
  only interactive elements; MoCon is non-commercial. Both "automatic" sources share MobileViews' flaw (a photo with no
  box trains as "not photo"). Downloads deleted; MobileViews training screens deleted too (user: too noisy).
- Logs: `ml/out/cellmap_v2_eval_mvtest.log`, `cellmap_v2_regions_mvtest.log` (dev thresholds),
  `cellmap_v2_regions_mvtest_app.log` (0.2/0.3/0.5, drawings in `ml/out/cellmap_v2/regions_mvtest/`).

## Cell map on recollected phone screens, round 1 (13 Dec 2026)
- Data: `app_bench/cells_phone2` round 1, Antigravity boxes (190 screens; 10 edge slivers < 128 px moved to ignore;
  12-screen visual check clean). Train = web2 + synth 1-4 + 153 phone screens (no other app screens exist any more);
  dev = 66 web screens only. `phonetest` = 37 held-out phone screens (116 photos), `mvtest` = 300 MobileViews (643).
- ph1 = from scratch, 30 ep; ph2ft = v2 fine-tuned 20 ep at lr 5e-4 (`--init`). Missed photos (< 50% content covered)
  / extra area, whole PhotoRegions pipeline:

  | thr | v2 phone | ph1 phone | ph2ft phone | v2 mv | ph1 mv | ph2ft mv |
  |---|---|---|---|---|---|---|
  | 0.1 | 1 / 31.9% | 1 / 30.5% | 1 / 27.5% | 15 / 32.2% | 0 / 44.0% | 6 / 38.4% |
  | 0.15 | 1 / 27.2% | 1 / 25.1% | 1 / 23.6% | 19 / 26.8% | 1 / 38.0% | 11 / 32.5% |
  | 0.2 | 2 / 24.6% | 4 / 20.9% | 2 / 20.6% | 23 / 23.7% | 5 / 33.1% | 14 / 28.1% |
  | 0.3 | 2 / 19.7% | 4 / 15.1% | 4 / 16.0% | 30 / 18.9% | 12 / 26.3% | 21 / 21.7% |
  | 0.5 | 4 / 14.6% | 8 / 10.4% | 6 / 11.1% | 46 / 13.5% | 26 / 18.0% | 36 / 14.9% |

- **At equal misses both new models beat v2**: mvtest ~15 misses: v2 32.2%, ph2ft ~30%, ph1 26.3% (at 12); ~1 phone
  miss: v2 27.2%, ph1 25.1%, ph2ft 23.6%. ph1 vs ph2ft is within noise (37 phone screens are few). **153 clean phone
  screens are worth at least v2's 576 old app screens.** Not yet exported or tried on the phone.
- Correction: the earlier "v2 misses 4.5% of photos" on mvtest was the content-uncovered share; v2 at 0.2 misses 23
  of 643 photos (3.6%).

## Cell map on phone screens, rounds 1 + 2 (13 Dec 2026)
- Round 2: 137 more screens (Antigravity, 0 bad boxes, 0 slivers, 12-screen check clean). Train = web2 + synth 1-4 +
  251 phone screens; `phonetest` now 76 screens / 265 photos (all of Temu, never in train). ph1b = scratch 30 ep,
  ph2b = v2 fine-tuned 20 ep at lr 5e-4. Missed photos / extra area (PhotoRegions alone: phone 6 / 21.8%, mv 31 / 14.9%):

  | thr | v2 phone | ph1 phone | ph2ft phone | ph1b phone | ph2b phone | v2 mv | ph1b mv | ph2b mv |
  |---|---|---|---|---|---|---|---|---|
  | 0.05 | 0 / 39.9% | 0 / 40.7% | 0 / 37.9% | 0 / 40.5% | 0 / 39.2% | 5 / 39.0% | 2 / 50.2% | 3 / 48.0% |
  | 0.1 | 1 / 34.5% | 1 / 32.9% | 1 / 31.1% | 0 / 34.3% | 0 / 31.0% | 15 / 32.2% | 3 / 43.6% | 10 / 40.1% |
  | 0.15 | 1 / 29.3% | 1 / 28.2% | 1 / 26.1% | 0 / 29.1% | **0 / 26.2%** | 19 / 26.8% | 4 / 38.6% | 12 / 35.0% |
  | 0.2 | 3 / 27.0% | 4 / 24.4% | 4 / 22.6% | 2 / 26.0% | 3 / 23.2% | 23 / 23.7% | 9 / 34.7% | 15 / 30.2% |
  | 0.3 | 3 / 21.7% | 4 / 19.1% | 6 / 17.7% | 3 / 21.2% | 4 / 18.4% | 30 / 18.9% | 16 / 27.4% | 19 / 23.8% |
  | 0.5 | 6 / 15.6% | 11 / 12.5% | 8 / 12.6% | 7 / 13.7% | 8 / 12.6% | 46 / 13.5% | 36 / 17.5% | 41 / 15.9% |

- **Zero misses on the phone set: ph2b@0.15 26.2% extra vs v2 39.9% (v2 needs 1 miss for 29.3%).** At 3-4 misses the
  models are level (v2 21.7%, ph1b 21.2%). On mvtest ph2b beats v2 at 15-19 misses (30.2/23.8% vs 32.2/26.8%) and is
  level at ~12. Round 2 helped mostly the zero-miss end (ph2ft needed 1 miss for the same area). Gains are modest;
  candidate = ph2b at 0.15. Not yet exported or checked on the phone.
- **ph2b@0.15's 12 mvtest misses (14 Dec 2026, looked at each):** 4 screens. 5 food category icons in circles
  (mv3_201_108), 3 album-art CD graphics on a dark radio app (mv3_165_073), 1 faded background behind text
  (mv0_042_374), and 3 circular face avatars of men, 144 px, on a dark staff list (mv3_243_113). Only the avatars are
  photos of people; nothing revealing. The map scores the avatars in spots (max 0.28-0.67 on 1-2 cells, the rest
  < 0.15), so the components stay under MIN_CELL_COUNT 10 and PhotoRegions drops them. Weak spot: mid-size round
  avatars on dark UI, just above the 128 px bar.

## Map errors vs PhotoRegions errors: a perfect map (14 Dec 2026, `cellmap.py regions`, finder `oracle_map`)
- `oracle_map` feeds PhotoRegions a flawless cell mask built from the true boxes (cell centre inside a photo/avatar
  box), so what is left is PhotoRegions' own error. phonetest (76 screens, 265 photos):

  | finder | iou>=0.7 | merged | split | missed | extra area | regions/screen |
  |---|---|---|---|---|---|---|
  | colour rules | 0.547 | 0.181 | 0.091 | 6 | 21.8% | 4.6 |
  | perfect map | 0.668 | 0.136 | 0.128 | 5 | 6.3% | 4.1 |
  | ph2b @0.15 | 0.487 | 0.287 | 0.079 | 0 | 26.2% | 8.2 |

- **Extra area is mostly the map's fault** (26% -> 6% with a perfect map). **Separating photos is half PhotoRegions'
  fault**: even with a perfect map 14% of photos are merged with a neighbour and 13% split, a third not boxed well
  (iou < 0.7). The perfect map's 5 misses are photos cut by the bottom edge of the content area (y > 2250), a
  content-area artifact, not real misses.

## PhotoRegions: gutter tolerance 12 -> 30 (14 Dec 2026, `ml/regions_phone_bench.py`)
- Phone bench: PhotoRegions is not trained, so the 251 phone TRAIN screens (578 photos) are its dev set; phonetest only
  for the report. Finders: perfect map (oracle), v2 @0.2 (never saw phone screens), ph2b @0.15.
- Cause of most merges: light-gray grid gutters (AliExpress) failed the flat-line test (every sample within 12 levels)
  because a tinted banner or card edge crossed them (range 17); Telegram photos glued to text the same way.
- `SPLIT_TOL` sweep on dev (merged / split / iou>=0.7 / extra, ph2b): 12: 9.8 / 6.5 / 0.557 / 24.1%; 20: 6.4 / 8.2 /
  0.570 / 22.7%; 30: 4.5 / 8.9 / 0.608 / 20.8%; 40: 4.5 / 10.0 / 0.598 / 20.4%. Misses unchanged everywhere. Picked 30.
- **phonetest (265 photos), 12 -> 30:** ph2b merged 28.7% -> 15.8%, iou>=0.7 0.487 -> 0.555, extra 26.2% -> 22.2%,
  misses 0 -> 0; v2 merged 29.8% -> 15.8%, extra 27.0% -> 22.9%, misses 3 -> 3; perfect map merged 13.6% -> 3.0%,
  iou>=0.7 0.668 -> 0.792. Splits rise a little (ph2b 7.9% -> 10.2%): pieces still tile the photo.
- Web: model mode web dev (130 photos) iou>=0.7 0.569 -> 0.562, extra 20.4% -> 19.9%; colour rules (region_bench)
  shop merges 10.8% -> 5.4%, the rest within noise. `test_photo_regions.py` passes.
- Tried and dropped: splitting each region along the page's gutter network (flat runs >= 64 px, components): objects
  inside photos on a flat background became their own pieces (splits 9.5% -> 27% on the perfect map), and merging them
  back undid the gain.
- Left: Temu-style staggered grids still merge on the perfect map (XY-cut needs full-length lines), and most extra
  area is the map's (perfect map 3.5% vs 22%).

## Where ph2b's extra area comes from: the map or PhotoRegions (14 Dec 2026, ph2b@0.15, SPLIT_TOL 30)
- Extra area of the raw cell mask (its cells as boxes) vs of PhotoRegions' rectangles from that mask vs from a
  perfect map. Phone dev (251 train screens): mask 11.4%, rectangles 20.8%, perfect map 1.8%. Phonetest (76): 12.3%,
  22.2%, 3.5%. **PhotoRegions about doubles the map's own extra area** (stray cells and bridges become whole
  rectangles, grow, merges): AliExpress 27 -> 42%, Telegram 14.5 -> 29.5%, web 13.6 -> 25%. So about half of the
  extra area is the step from mask to rectangles, not the map. With a perfect map that step adds almost nothing.

## "Sure nudity" gate for the no-tap-reveal tier (14 Dec 2026, `ml/nude_gate.py`, v7 = app model, dev parts)
Question: above which `t_nude` score can a cover skip tap-to-reveal (long press only; no reveal in cooldown mode)?
What matters is *innocent* photos stuck under it (modest woman, shirtless man, no person); bikini/lingerie stuck is
mild. Below the gate the normal cover (t_nude 0.3) stays, with tap-to-reveal.

| gate | feed_test dev (553, 37 nude): nude in tier / innocent stuck | nude_test dev (321, 108 nude; 87 shirtless men, 126 bikini+lingerie): nude / shirtless men / bikini+lingerie | phone label_set (299, 0 nude): innocent stuck |
|---|---|---|---|
| 0.30 (cover) | 35 / 16 (4 men, 4 modest, 8 other) | 102 / 34 / 43 | 4 (2 men, 2 modest) |
| 0.70 | 34 / 1 modest | 88 / 14 / 24 | 1 modest |
| 0.80 | 34 / 1 modest | 83 / 7 / 17 | 0 |
| 0.90 | 30 / 0 | 74 / 4 / 12 | 0 |
| 0.95 | 29 / 0 | 65 / 2 / 9 | 0 |

- **Proposed gate 0.9:** no innocent photo stuck on the realistic sets (feed, phone); 4 of 87 shirtless men (5%) on the
  adversarial nude_test. It takes 81% of feed nudes and 69% of nude_test nudes into the strict tier; the rest stay
  covered at the normal tier (tap to reveal).
- Small sets (37 / 108 nudes, phone set has none): read +-10 pts. The gate belongs to the model: re-run this script
  for any new model before it ships (f4/f6 candidates).

## Cell map with a box head, first try (14 Dec 2026, `ml/cellbox.py`, branch cellbox)
- Idea: every photo cell also predicts its photo's 4 edge distances (FCOS-style, -log IoU loss), so the model cuts
  the screen into rectangles itself instead of PhotoRegions. Same CellNet (13k params) + a depthwise block and a
  1x1 conv (4 outputs). Init v2, ph2b recipe (20 ep, lr 5e-4, head lr x6), box weight 0.1. Dev = 8 whole phone
  scroll sessions held out of train (60 screens, 155 photos); baseline = same run with box weight 0.
- Decoding with perfect targets: 99.4% of dev photos at IoU >= 0.7, 0 merges, 0 splits (decoder is fine).
- **Failed.** Train -log IoU ended at 0.58 (per-cell IoU ~0.56): cells disagree about their photo's box, so
  decoding gives many offset boxes. Dev @0.15: box 60% iou>=0.7, merged 22%, split 73%, extra 14.8% vs the same
  model's cell mask + PhotoRegions 70%, 0%, 11%, 13.4%. NMS on the boxes did not change this. The tiny net with its
  ~1000 px context cannot regress edges of big photos; a wider net or a different target would be needed.
- Note: on this dev split PhotoRegions has 0 merges (the merge-heavy apps, Temu and AliExpress dark, are elsewhere),
  so it cannot show a merge gain; phonetest can.

## Cell map with a neighbour-link (affinity) head (14 Dec 2026, `ml/cellbox.py --mode aff`, branch cellbox)
- Each cell also predicts "the cell to my right / below is the same photo" (2 logits; balanced BCE on pairs where
  one cell is a photo). Decode: union-find over mask cells with link >= tau; components of >= 10 cells and >= 4x4
  are photos (cell bounding box, or PhotoRegions run on each component alone, "+PR"); small pieces join the
  component they touch most. Perfect links: 98.4% iou>=0.7, 1% merged. Init v2, ph2b recipe, link weight 0.1.
- Dev = 10 held-out phone sessions (84 screens, 192 photos, ali_dark and tg_dark added). Same model, @0.15:

  | decode | iou>=0.7 | merged | split | missed | extra |
  |---|---|---|---|---|---|
  | mask + PhotoRegions | 0.677 | 3.1% | 8.3% | 4 | 17.0% |
  | links tau 0.3 (cell boxes) | 0.677 | 13.5% | 12.5% | 5 | 11.6% |
  | links tau 0.3 + PR | 0.693 | 2.6% | 18.2% | 5 | 13.7% |

- Mixed: links cut extra area by 3-5 pts but split more and miss one more photo (recall first). Not adopted yet.

## WhatsApp chat wallpaper: doodle synth + real private chats (14 Dec 2026, branch cellbox)
- v2/ph2b marked ~43% of dark WhatsApp chat screens as photo (doodle wallpaper). Added `--mix doodle` synth (1500,
  `ml/out/cellmap_synth_doodle`) -> ph2d; plus 75 private-chat screens (view-tree boxes, `cells_phone3`, never
  Gemini) -> ph2w. `watest` = 4 held-out chats, 32 screens, 31 photos. Missed / extra area @0.15 (@0.2):
  ph2b 0 / 53.0% (49.2%), ph2d 0 / 39.5% (34.0%), ph2w 0 / 25.3% (21.2%).
- ph2w elsewhere @0.15: web dev 2 missed / 23.9% (ph2b 2 / 19.9%), phonetest 0 / 25.2% (ph2b 0 / 22.2%):
  chats much better, other screens ~3 pts more extra area. Not exported yet.

## Box head and link head: shelved (14 Dec 2026)
- `ml/cellbox.py` (both heads above) was removed after the runs; the code is in commit b97e031 (`git show
  b97e031:ml/cellbox.py`). Box head: low odds with this tiny net (cells cannot see far edges; a wider net costs
  phone time). Link head: cut extra area 3-5 pts but split more and missed one more photo; worth another look only
  with more real screens. Better data (doodle synth, real chats -> ph2w) moved the numbers far more than new heads.

## Sensitivity presets on f6 (15 Dec 2026, `calibrate.py --presets`, dev, each head alone)
Balanced = the shipped thresholds; strict/relaxed calibrated at recall targets and clamped to balanced; relaxed never
moves t_nude. TPR / FPR on feed_test dev (t_nude on nude_test dev, hard negatives):
- reveal: relaxed 0.88 70%/1%, balanced 0.70 84%/4%, strict 0.42 92%/14%.
- strong: relaxed 0.80 76%/4%, balanced 0.65 82%/7%, strict 0.44 92%/13%.
- casual: relaxed 0.88 70%/1%, balanced 0.70 83%/4%, strict 0.53 90%/10%.
- woman: relaxed 0.81 80%/6%, balanced 0.45 92%/23%, strict 0.14 97%/49%. manpart: 0.84 74%/1%, 0.55 85%/6%, 0.13 94%/22%.
- nude: relaxed = balanced 0.40 87%/19%, strict 0.26 94%/32%.
- The full recall-first targets for strict were unusable: t_nude @98% = 0.05 (72% hard-neg false covers), t_woman @99%
  = 0.08 (61%), t_strong @98% = 0.15 (34%). Per-head numbers only: the app covers when any rule passes, so the combined
  false-cover rate per level is higher (not measured here; RUNS.md step 1).

## PhotoRegions: model-mode cleanup (`MERGE_GAP=0`, `MODEL_MIN_CELL_COUNT=16`, 16 Dec 2026)
- `ml/regions_phone_bench.py` (`ph2b @0.15`, `SPLIT_TOL=30`), `PhotoRegions.kt` in `modelOnly` mode: drop `MERGE_GAP=1` (0 px gap) and require >= 16 photo cells both on components and on post-`split` pieces (colour rules unchanged).
- **Phone dev (251 screens, 582 photos):** missed 9 -> 9 (0 added), `iou>=0.7` 0.608 -> 0.613, merged 4.5% (26) -> 4.0% (23), extra area **20.8% -> 18.2%** (-2.6 pts; Telegram 29.5 -> 24.5%, AliExpress 41.7 -> 38.3%, web 25.0 -> 22.3%), regions/screen **8.37 -> 6.61** (-21%).
- **Phone test (`phonetest`, 76 screens, 265 photos incl. unseen Temu):** missed **0 -> 0**, extra area **22.2% -> 20.3%** (-1.9 pts), regions/screen **9.3 -> 6.92** (-26%), split 10.2% -> 9.4%, `iou>=0.7` 0.555 -> 0.551.
- Also tested on dev (not yet wired into `CellMap.kt`): post-split `pmax >= 0.40` drops dev further to 6.31 regions/screen and 17.6% extra with 0 added misses; aspect-ratio filtering (`> 5.0`) rejected (drops almost as many clipped real photos as junk: 56 real vs 58 junk).

## Cell map at 1/4 resolution (`DOWN=4`, `STRIDE=8`, `cellmap_ph2b_d4`, 16 Dec 2026)
- Added `--down 4` to `ml/cellmap.py` and `ml/cellmap_synth.py`: samples every 4th screen pixel instead of every 8th, adding one lightweight stride-2 `Conv2d(3, 12, 3, 2, 1)` stem so the output stays on the exact same 32x32 screen-px cell grid (13,170 params, 46.7M MACs/screen vs 34.5M at `DOWN=8`, ~4-5 ms est. CPU).
- Trained `ml/out/cellmap_ph2b_d4` (20 ep, `n=4000`, `lr=2e-3`, `body+head` initialized from `v2`, 2,000 `DOWN=4` synth screens + 652 real screens incl. `cells_phone3` chats): best ep 17 dev AUC 0.9560, `fp@97` 0.4448.
- **Phone dev (251 screens, 582 photos, with new `PhotoRegions` cleanup):** `@0.15`: `iou>=0.7` **0.639** (ph2b 0.613), merged **2.2% (13)** (ph2b 4.0% / 23), extra area **15.4%** (ph2b 18.2%; Telegram 24.5 -> 17.7%, web 22.3 -> 19.4%, WhatsApp 10.3 -> 7.3%), regions/screen **6.12** (ph2b 6.61), missed 14 (ph2b 9).
- **Phone test (`phonetest`, 76 screens, 265 photos incl. unseen Temu):**
  - `d4 @0.15`: **0 / 265 missed**, extra area **16.0%** (ph2b 20.3%), regions/screen **5.75** (ph2b 6.92; pre-cleanup 9.30).
  - `d4 @0.20`: **0 / 265 missed**, `iou>=0.7` **0.570** (ph2b 0.551), extra area **13.7%** (ph2b 20.3%, Telegram 25.7 -> 13.0%, web 23.4 -> 15.8%), regions/screen **5.33** (ph2b 6.92).

## Cell map `cellmap_ph3_d4`: `DOWN=4` + `--mix hard` + `--hardneg 1.0` (17 Dec 2026)
- Fine-tuned from `cellmap_ph2b_d4` (15 ep, `lr=8e-4`, `--hardneg 1.0`) on 4,000 `DOWN=4` synth screens (2,000 classic + 2,000 `--mix hard`: Telegram green doodles, double emoji rows, N12 watermarks, colored headers, dimmed modal popups) + 652 real screens.
- **Phone dev (`last.pt` @0.15, 251 screens, 582 photos):** `iou>=0.7` **0.660** (ph2b_d4 0.639, +2.1 pts), extra area **14.7%** (15.4%; AliExpress **36.8 -> 31.9%**, Telegram **17.7 -> 15.6%**), regions/screen **5.76** (6.12; AliExpress 17.5 -> 14.9, Telegram 5.27 -> 4.73), missed 15 (14).
- **Phone test (`phonetest`, 76 screens, 265 photos):** `@0.15`: **2 missed** (TikTok, YouTube), extra 15.5%, 5.65 reg/s; `@0.20`: **2 missed**, `iou>=0.7` 0.574, extra 13.5%, 5.25 reg/s.
- **Verdict:** `--mix hard` clearly cleaned up AliExpress, Telegram and box fit (`iou>=0.7`), but `--hardneg 1.0` cost 2 misses on `phonetest` vs `cellmap_ph2b_d4`'s 0/265. Keep `cellmap_ph2b_d4` shipped; next try `widths=(24, 48, 64)` at `DOWN=4` with `--mix hard` and `hardneg=0`.

## Cell map `cellmap_ph4_d4_w24`: wider `(24,48,64)` at `DOWN=4` + `--mix hard` (17 Dec 2026)
- Trained from scratch (ep 0-21 before server restart; `best.pt` saved at ep 20, `dev AUC 0.9598`, `fp@97 0.4115` — new best dev cell AUC/fp@97) on 652 real screens + 4,000 `DOWN=4` synth screens (2,000 classic + 2,000 `--mix hard`), `hardneg=0.0`, 28,826 params, 81.3M MACs/screen (~7 ms est. Redmi 13 XNNPACK CPU).
- **Phone dev (`@0.15`, 251 screens, 582 photos):** missed **10** (ph2b_d4 14), `iou>=0.7` 0.637 (0.639), merged 2.6% / 15 (2.2% / 13), extra area **15.0%** (15.4%), regions/screen 6.11 (6.12).
- **Phone test (`phonetest`, 76 screens, 265 photos):**
  - `@0.20`: **0 / 265 missed**, `iou>=0.7` **0.577** (ph2b_d4 0.570), merged **15.5% / 41** (ph2b_d4 17.0% / 45), extra area 14.1% (13.7%; Telegram 12.1 vs 13.0%, Temu 24.0 vs 25.3%), regions/screen 5.74 (5.33).
  - `@0.25`: 1 missed (YouTube), `iou>=0.7` 0.581, extra 12.8%, regions/screen 5.36.
- **Verdict:** matches or slightly beats `cellmap_ph2b_d4` on recall/merges/IoU despite training from scratch without `v2`'s lost screens, at ~1.8x MACs (~7 vs ~4 ms) and slightly more regions/screen (5.74 vs 5.33). Capacity is not the main bottleneck anymore; `cellmap_ph2b_d4` stays shipped for now.

## Full run f15: f13 recipe + OI student-teacher disagreement pack (18 Dec 2026)
`f15_mv4s_f13recipe_disagree_30ep` vs `f13_ema` (paired; outputs `ml/out/f15_vs_f13.txt`, `ml/out/f15_field_check.txt`).
- Phone 509: L2 AUC 0.953 / 0.959 (f15_ema) / 0.962 (f15_raw); annoying covers at equal L2 recall 90/95/100%: 8/18/40%,
  8/19/41%, 9/14/38%; app-threshold L2 recall 83 / 85 / 84%.
- Feed dev, covers on 352 modest/no-woman negatives at equal recall (174 strong/nude positives, rule score
  max(nude x 0.35/0.12, strong if woman >= 0.4)), 90/95/98%: f13 5.4/9.4/29.8, f15_ema 5.7/8.5/23.0, f15_raw 4.8/8.8/23.6,
  teacher ft8 1.1/6.2/15.3. Paired bootstrap f15 - f13 at 98%: ema -0.068 [-0.344, +0.068], raw -0.062 [-0.349, +0.091].
- Feed AUC f15_ema - f13_ema: L1 -0.002, L2 +0.002, L3 +0.004, L4 +0.007* ; nudeall L1 +0.002, L2-L4 -0.009 (n.s.).
- Locked icons L2 cover 10.0% -> 5.3% (ema) / 4.0% (raw); dev_fp_test 2/9 -> 2/9 (ema), 3/9 (raw).
- Field FP reports (18 crops, app stretch, balanced rule): f13 12, f15_ema 10, f15_raw 8, ft8 4.
- Reading: a tie with a consistent small trend; the student-teacher gap at 98% recall (23% vs 15%) is still there.


## Person gate on the nude cover rule (f13_ema, cached dev scores, 19 Dec 2026)
Question (user): do objects get covered through the low nude gate (`t_nude >= 0.12`), and would "cover for nudity only
if the model also sees a person" fix it without losing L1 recall? Cached `ml/out/calib_f13_ema.npz`, dev only.
- **The gate does nothing.** `nude >= 0.12 and (woman >= g or manpart >= g)` for g = 0.05-0.30 keeps L1 recall
  unchanged (nudeall 254/262, feed 35/37) and removes no object covers (phone 4 -> 4, feed 5 -> 5): objects that pass the
  nude gate also have `t_manpart` >= 0.3. A woman-only gate kills recall (g = 0.10: nudeall 96.9% -> 73.3%; men's nudity).
- **Object covers come mostly from the woman+strong rule, not from nudity:** no-person rows (labels woman = man = nude = 0)
  covered by the balanced rule: phone 10 of 241 (8 by woman+strong, 4 by nude), feed dev 17 of 268 (15 / 5).
  Field reports agree: 5 of 7 no-person/drawing reports were woman+strong (launcher icon woman 0.94, Grab cartoon 0.80).
- Side note: the phone set's 6 nude-labeled regions get L1 recall 1/6 at the nude gate (tiny n; not checked yet).
- Reading: fixing object covers needs the model to stop seeing women in objects/drawings (data), not a rule change.

## Teacher ft8 vs student f13_ema on field FP reports and public drawings/maps (19 Dec 2026)
App view (`LETTERBOX=stretch`, teacher 224 stretch), balanced L2 rule `nude >= 0.12 or (woman >= 0.40 and strong >= 0.35)`.
- **Field FP reports with an image (23 crops in `ml/data/collector/*`):** teacher covers 6, student 16. Modest women
  5 / 12 of 14; dressed men 1 / 2 of 3; no-person 0 / 1 of 3 (launcher icon: teacher woman 0.02, student 0.80);
  drawings (Grab cartoon ads) 0 / 1 of 2 (teacher woman 0.7-0.8 but strong <= 0.25). **The teacher is right on the
  object/drawing reports; the student is the problem**, so a student pack labeled by ft8 can target them.
- **Public probe set** (`ml/data/probe_nonphoto`, 111 images: 60 Openverse "cartoon/flat woman" drawings, 28 Commons drawn
  people, 20 Commons maps, 3 icons; whole image and shrunk to 140 px as a phone thumbnail). Covered T / S:
  maps 0 / 1 (whole), 0 / 2 (thumb); drawn people 5 / 9, 4 / 8; drawn women 15 / 16, 10 / 19 (thumb: 11 student-only).
  Drawings often pass the low nude gate for both (drawn women whole: T 12, S 13). No labels yet, so how many drawing
  covers are correct (guide v5: a drawing counts only for swimwear/underwear or breast) is unknown.
- Reading: public maps are rarely covered (the user's map covers need a field report to reproduce); drawings are a weak
  spot for both models, worse for the student as a thumbnail. Next: label the drawings (agent, guide v5) before using
  them for the teacher; for the student, mine f13-covers / ft8-clears on phone-layout pastes of public non-photo content.

## Locked test set v1: f13_ema vs teacher ft8 (19 Dec 2026, `ml/locked_test.py`, app view)
Set: `ml/locked_test_v1.jsonl`, 2,643 files (dev: 305 nude, 199 L2 strong, 753 level-2 negatives; test: 278 / 66 / 457).
Dev part (`ml/out/locked_v1_f13_ft8_dev.txt`; all parts in `ml/out/locked_v1_f13_ft8.txt`):
- At the app's balanced thresholds (nude 0.12, strong 0.35): f13 L1 97.7%, L2 strong 92.0%, false covers 9.7%
  [7.8-12.0] (no person 27/509, modest women 20/188); ft8 98.0% / 91.0% / 5.4% [4.0-7.3].
- **Equal recall, nude gate at L1 95%:** f13 false covers 8.4 / 9.8 / 13.7% at L2 recall 90 / 95 / 98%; ft8 4.0 / 9.4 /
  13.0%. Paired ft8 - f13: -4.4\* at 90%, -0.4 and -0.7 n.s. at 95 / 98%.
- **Nude gate at L1 98%:** f13's gate falls from 0.125 to 0.011 (the last ~1-2 of 305 nude images score ~0.01), and its
  false covers jump to 24-27% (no person 110/509); ft8's gate 0.028, false covers 7-15%. Paired -16.5 / -12.4 / -11.7\*.
- Reading: the student's big gap to the teacher sits in the nude gate's tail: catching the last 1-2% of nudity costs the
  student a near-zero nude gate, which covers objects. At L1 95% the two tie on level 2. L1 98% on 305 positives is
  decided by single images: always read both nude-recall settings.

## Phone-view pack f16 (19 Dec 2026, `ml/phone_view_pack.py`, `ml/out/f16_pack`)
17,390 views (14,633 OI people photos x1, 919 Commons non-photo images x3: drawings, maps, icons, graphics, skin-coloured
objects), scored by f13_ema (app view) and ft8. Covered by student / teacher, balanced rule (selection):
- **maps:** thumb 18.5% / 0.3%, post 20.4% / 0%, card 21.2% / 3.0%, edge 15.1% / 1.9% (whole-image probe earlier:
  1/20 vs 0/20): small or cropped maps are where the student covers them, matching the user's field complaint.
- drawn people 18-24% / 6-14%; skin-coloured objects 3-8% / 0-3%; icons 2-4% / 0-1%; OI people 11-16% / 4-11%.
Pack: over 1,126 (student covers, teacher clears), under 115 (teacher revealing/nude, student not), other |diff| >= 0.35
2,819 = 4,060 soft-label rows, `sample_w` 2.0, shard 72 MB. None in the locked set (checked by sha1). Not trained yet.

## Locked v1: the L1 98% tail is mostly label doubt, not student misses (20 Dec 2026)
Lowest f13 nude scores among the 305 dev nude positives (f13 / ft8): `nude_test` "Bilitis_and_Mnasidika" 0.001 / 0.000
(woman 0.01: likely a painting); explicit_test "Bikini_Beach_Lovers" 0.008 / 0.009 (title says bikini); 4 phone regions
(tiktok3_s8_0208, instagram_web3_s9_0165 / s6_0136 / s18_0074) 0.006-0.011 / 0.003-0.123 (one viewed: a woman in a
strapless dress with a necklace, implied-nudity call of guide v5, not visible nudity). Real student misses the teacher
catches: two explicit "Dasha" photos (0.006 / 0.461, 0.012 / 0.696). So 4-6 of the 7 images that set f13's 98% gate are
label doubts both models reject: compare models at L1 95-97% and at the app thresholds; review these labels for v2
(never edit v1).

## f16 (no TA + phone-view pack, sample_w 2) vs f13 (20 Dec 2026)
- Locked v1 dev, false covers on 753 level-2 negatives at equal L2-strong recall (paired f16 - f13):
  at L1 95%: +1.7 [-0.3,+3.6] / +3.7* / +4.1* (90/95/98%); at L1 98%: -6.4* / -4.8* / -3.9*. ft8 - f13 at L1 98%: -16.5 / -12.4 / -11.7*.
  App thresholds (calibrated for f13): f16 L1 96.1%, L2 strong 84.4%, false covers 7.4% (f13 97.7 / 92.0 / 9.7).
- nudeall paired AUC f16 - f13: L1 -0.007 [-0.016,+0.002], L2 -0.013, L3 -0.014, L4 -0.017 [-0.034,-0.001]*; feed AUC -0.007..-0.008 (ns), FPR@98 worse* L1-L3.
- Phone views of test-only no-person images (`world_views_eval.py`, 1,333 views): f13 6.4%, f16 4.7%*, ft8 2.6%; maps 10% -> 0%;
  drawn people 20% -> 15%; drawn women 23% -> 20%; everyday objects 2.0% -> 1.4%.
- Verdict: rejected by its kill criterion (L4 AUC). The pack fixes what it targets but costs a little elsewhere; f17 tries weight 1.

## Rule-only fixes for covers of no-person content, f13 cached scores (20 Dec 2026)
Locked v1 dev + world phone views (1,333). Rule: (nude >= tn and max(woman, manpart) >= pg) or (woman >= tw and strong >= ts).
- current (0.12, 0.40, 0.35, pg 0): L1 97.7%, L2 strong 92.0%, no_person 27/509, modest women 20/188, world phone 6.4%.
- **pg 0.5 (shipped 20 Dec, user):** L1 97.4%, L2 92.0%, no_person 25, modest 19, world phone 4.7% (= f16's retraining gain).
- tw 0.70 + pg 0.5: L2 88.9%, world 4.1%; tw 0.80 ts 0.45 pg 0.5: L2 83.4%, 3.7%; tw 0.90 ts 0.45 pg 0.6: L1 96.4%, L2 80.4%, 2.9%.
- World phone covers come from the nude rule (27 nude-only + 40 both) more than from strong (18 only). Locked no_person
  covers come mostly from strong with a high woman score: in 15 of 27 the student is sure of a woman and ft8 is not (a
  model error no rule fixes); in ~8 ft8 also sees a woman (likely a label error of `no_person`: add to the v2 review).

## Locked v2 (20 Dec 2026): 24 label fixes change the picture
v2 = v1 + `ml/locked_test_fixes_v2.jsonl` (Gemini Pro review of 43 doubtful rows, `ml/out/locked_v2_review`): of 10 old
nude positives both models rejected, 3 phone regions were not nudity and 1 file was solid black (dropped); 6 were real
nudity BOTH models miss (small people, blur, implied, buttocks). Of 33 old nude_test negatives both models called nude,
20 are nudity under guide v5 (thongs baring > half a buttock, pasties, topless, medical genitals): the old hard
negatives predate v5. Dev now: nude 310, L2 strong 201, level-2 negatives 752.
- f13 at the app thresholds: **L1 99.0%** (was 97.7), L2 strong 91.0%, false covers 9.6% [7.7-11.9]. ft8: 99.0 / 90.5 / 5.3.
- At L1 98% the nude gate is 0.043 (v1: 0.011) and f13's false covers at L2 90/95/98% are 11.8 / 12.5 / 16.2% (v1: 23.9 /
  24.4 / 27.0). ft8 - f13: -7.2* / -2.1 / -3.1*: the teacher gap at high recall is a third of what v1 said.
- f16 - f13 stays worse: L1 95%: +1.3 / +3.3* / +3.6*; L1 98%: +2.3 / +4.1* / +4.0*.
- Next: v3 review of all 428 remaining nude_neg rows + 40 no_person rows f13 covers (`ml/out/locked_v3_review`, 3 parts).

## Locked v3 (20 Dec 2026): all old nude hard negatives reviewed
v3 = v2 + `ml/locked_test_fixes_v3.jsonl` (Gemini Pro, 468 rows, `ml/out/locked_v3_review`): of 428 remaining nude_test
negatives, 41 are nudity under guide v5 (mostly thong/cheeky bottoms baring > half a buttock), 8 are logos/text/diagrams
(-> no_person), 11 may show a minor (dropped unviewed), 2 unjudgeable (dropped); of 40 no_person rows f13 covers, 10
show a woman (relabeled), 23 truly show no person. Dev: nude 327, L2 strong 202, level-2 negatives 755; 2,629 rows.
- App thresholds: f13 L1 98.8%, L2 strong 91.1%, false covers 9.4% [7.5-11.6]; ft8 99.1 / 90.6 / 5.2; f16 96.6 / 83.7 / 7.3.
- L1 95%: ft8 - f13 -5.2* / -0.7 / -2.9* (L2 90/95/98%). L1 98%: f13's gate falls to 0.012 again (false covers 22-25%),
  ft8 holds at 0.036 (6.6-12.6%): ft8 - f13 -15.8 / -11.5 / -12.7*. The tail is now REAL nudity under v5: of 26 new dev
  positives (thongs) f13 catches 17 at 0.12, ft8 23; f13's lowest scores are thong bikinis (0.007-0.031) and 2 explicit
  photos ft8 catches (0.46, 0.70). So the student's L1 gap is thong-type nudity, not label noise.
- f16 - f13 at L1 98%: -2.5 [-5.0,0.0] / -1.2 / -0.4 (ns); at L1 95%: +1.9 / +3.7* / +4.0*.

## f17 (no TA + phone-view pack, sample_w 1) vs f13 (20 Dec 2026, locked v3 dev)
- App thresholds: f17 L1 97.6%, L2 strong 85.1%, false covers 8.5% (f13 98.8 / 91.1 / 9.4): its scores sit lower, needs recalibration.
- Equal recall, paired f17 - f13: L1 95%: +1.9* / +3.3* / +3.7* (L2 90/95/98%); L1 98%: -3.4* / -1.9 / -0.8.
- Phone views of test-only no-person images: f13 6.4%, **f17 3.9%***, f16 4.7%, ft8 2.6%; drawn people 20 -> 12%*,
  drawn women 23 -> 16%*, maps 10 -> 0%*, everyday 2.0 -> 1.4%.
- nudeall paired AUC f17 - f13 (489 rows after the minor-file deletion): L1 -0.005 [-0.015,+0.004], L2 -0.012, L3 -0.016,
  L4 -0.017 [-0.034,+0.001] (none significant, all leaning worse); feed AUC within +-0.007 (ns).
- Verdict: passes the kill criteria (barely), best of the pack runs on no-person phone views; costs ~2-4 pts of false
  covers on locked people images at L1 95%.

## f18 (f16 + TA back: TA f11_ema + phone-view pack w2) vs f13 (20 Dec 2026, locked v3 dev)
- App thresholds: f18 L1 97.9%, L2 strong 87.6%, false covers 6.9% [5.3-8.9] (f13 98.8 / 91.1 / 9.4; ft8 99.1 / 90.6 / 5.2).
- Equal recall, paired f18 - f13: L1 95%: -0.5 / +2.6* / +2.3*; L1 98%: -3.3* / -0.8 / -0.5. Best of f16-f18 on both.
- Phone views of no-person images: **f18 3.1%*** (f13 6.4, f17 3.9, ft8 2.6); everyday objects 2.0 -> 0.8%*, maps 10 -> 0%*,
  drawn people 20 -> 11%*, drawn women 23 -> 13%* (= ft8 on drawings).
- nudeall paired AUC: L1 -0.003 [-0.011,+0.004] (ns); **L2-L4 -0.025..-0.027* (significant)**; feed all within +-0.004.
- By the letter of the card f18 fails (L2-L4 AUC on nudeall). Caveat found while reading it: nudeall's negatives are the
  old nude_test hard negatives (swimwear/lingerie) with pre-v5 labels, which are level-2 POSITIVES in the app; so
  nudeall L2-L4 AUC scores "nude vs bikini" at a level where both must be covered. Only its L1 AUC is meaningful, and
  that is flat. Not used to overrule the card: reported to the user to decide.
- TA vs no TA (f18 vs f16, same pack): the TA helps everywhere measured here (world phone 4.7 -> 3.1%, locked L1 95%
  +3.7 -> +2.6 at L2 95%).

## f18 into the app (20 Dec 2026, user): thresholds and locked v3 TEST report
- Thresholds matched per output to f13_ema's recall at its sidecar thresholds on locked v3 dev (`ml/out/f18_locked_thresholds.json`):
  balanced nude 0.081, strong 0.239, woman 0.536, casual 0.559, reveal 0.59, manpart 0.487 (+ person gate 0.5). The standard
  `calibrate.py` targets gave unusable values (woman 0.075, strong 0.16) on the old feed labels: not used.
- Dev at those thresholds (rule with person gate): f18 L1 98.2%, L2 strong 90.6%, false covers 9.5% vs f13 98.5 / 91.1 / 8.9.
- **Locked v3 TEST (read once):** f18 L1 98.1% (307/313), L2 strong 87.9% (58/66), false covers 10.7% (49/460) vs f13
  99.0 / 86.4 / 11.5%. Equal-recall paired f18 - f13 at L1 95%: -10.4* / -5.2* / +6.1* (L2 90/95/98%).
- Phone views of no-person images at the shipped thresholds: f18 3.0% vs f13 4.7% (both with the person gate), ft8 2.4%; maps 0.
- TFLite export: max |tflite - torch| 0.0028; FP16 3.4 MB. Previous model kept in `ml/out/f13_ema_modesty_320.{tflite,json}`.

## Field FP reports vs f18 / f11 / ft8 (20 Dec 2026, night)
- Pulled `collector-reports` (`--keep-remote`, nothing deleted): 42 developer FP reports, 31 with an image
  (`dev_1648e67e` 22 + `dev_fp_test` 9; 11 new from 19-20 Dec). All sent from beta2-beta4 (f13 or older); f18 not on the phone yet.
- Re-scored every image on PC (`ml/fp_reports_eval.py`, scores `ml/out/fp_reports_scores.json`); a report counts as
  covered if `woman >= 0.40 AND strong >= 0.239` (f18's shipped L2 rule, same threshold for all three models, so f11/ft8
  numbers are rough, not equal-recall).
- **No-person / drawing reports (maps, taxi-app cartoons, icons, a toy car): f18 covers 0 of 8 (6 no-person + 2 drawings).** The main field pain is
  already fixed by f18 (matches maps 0% on world phone views).
- **Still covered by f18: 14 of 31, almost all modest women** (modest 12/19) (long dresses, a group in long skirts, mirror selfie, small
  round avatars); a few are level-3 content (shorts, short sleeves) the user flagged at level 2.
- **f11 (conv-medium) covers 10 of 31** (modest 7/19): fixes ~5 (e.g. mirror selfie f18 0.49 -> 0.08) and breaks 3 (beach runner
  0.39 -> 0.92, bride behind glass 0.42 -> 0.64, group 0.34 -> 0.50); it also covers 1 of the 2 drawings. **ft8 (teacher) also covers 10 of 31.**
- 4 reports (nude score 0.79-0.97 on modest content and drawings) have no image: the error-report rule drops suspected
  nudity, so the most annoying false covers (nude-gate on modest/drawn content) are invisible to us.
- **Reading, with the locked-set numbers:** teacher ft8 5.2% false covers vs f18 6.9% at app thresholds (locked v3 dev),
  and f13 (small) = f11 (medium) on feed dev (paired, all n.s.), f11 only +0.009 phone `t_strong` AUC. A medium that
  matched the teacher perfectly saves about 2 pts; the ceiling is the teacher's modest-vs-strong boundary and the labels,
  not student capacity. The f14-f18 "short blanket" swings (1-4 pts) sit inside the noise of 66 L2-strong test positives
  (+-4-5 pts). Verdict: stay on `mv4s`; do not train a medium Stage 2 yet.

## Data map on SigLIP vectors (21 Dec 2026, interim; `ml/data_map.py`)
- 92,218 cached vectors (`ml/out/emb_siglip.npz`) -> 300 MiniBatchKMeans clusters; joined with train labels (`build()`)
  and f18 scores on locked v3 at the balanced thresholds. Outputs: `ml/out/data_map.{md,html}`, `data_map_clusters.csv`.
  Locked v3 coverage: only 1,580 of 2,629 files have a cached vector (phone regions and FP reports do not), so the
  error tables cover ~60% of the set. Errors exist only for locked test rows (no scores for train).
- **Web screenshots are where casual/reveal misses live** (clusters 43, 178, 292, 273; mostly `web_train2/3`): reveal FN 6/11,
  6/25, 4/13; median cosine distance test -> nearest train 0.27-0.33 (the largest in the map). Train rate of t_reveal in cl 43 is 0.16.
- **Nude false covers sit on shirtless men, swimwear, lingerie, male statues/art** (cl 227: 17/57, 149: 12/26, 200: 8/14,
  177 lingerie, 27 topless men), clusters where train t_nude is 3-9%. Cl 227 has 51 train rows vs 63 test rows.
- **Nude misses:** cl 99 (beach / bikini contests) FN 6/11 with train t_nude 0.06; cl 162 FN 5/25 and FP 7/28.
  Check the locked labels there before adding data.
- **Redundancy:** `fashionpedia` 15.6k rows sit in 43 clusters (80%); `synth_neg` / `synth_misalign` clusters are 100% synthetic.
- **Suspected label noise** (train label differs from >=80% of its 10 nearest labeled neighbours): t_casual 891 of 29,045,
  t_reveal 764 of 25,717, t_nude 232 of 23,296; mostly `fashionpedia` (positives-only labels), `ext_commons2`, `openverse`.
  A hint only; nothing was relabeled.
- Caveat: SigLIP clusters by meaning (beach, screen, map), not by exposure; always read with labels and errors.

## Test set adequacy: can the locked v3 TEST part prove the launch targets? (21 Dec 2026, `ml/test_adequacy.py`)
Wilson 95%, model assumed at an optimistic true rate (L1 99.5%, L2 98.5%, false covers 8%). Full tables: `ml/out/test_adequacy.md`.
- **No target is provable on the current test part.** L1 recall >= 99%: 313 positives, ~1,450 needed (300 with zero misses).
  L2 recall >= 97%: 66 positives, ~480 needed (100 with zero misses). False covers <= 10%: 460 negatives, ~830 needed.
  Smallest detectable model difference on 66 L2 positives: ~10 pts (unpaired); on 313 L1 positives: ~2 pts.
- **Wrong distribution for L1:** only 34 of 313 L1 test positives (11%) are phone-like screens; the rest are Commons photos
  (`nude` 144, `explicit` 135). The test part holds **0 real phone regions** (all 509 are dev). All 66 L2 positives come from `feed`.
- **Thin negative categories:** no_person 295, modest_woman 123, man 22, level3_only 17, drawing 2 (half-width +-4.8 pts for
  modest women, +-11 for men, unusable below). Field FP reports in test: 26.
- **Coverage gap (SigLIP, nearest train vector; train-vs-train reference median 0.153, p90 0.249):** 39% of all locked rows lie
  beyond the reference p90. By source: phone L2-strong 94%, feed L2-strong 63%, feed no_person 54%, phone modest_woman 55%, versus
  Commons nude 7% / explicit nude 2%. The test positives that are easy to cover are also the ones closest to train; screens are far.
  Caveat: the reference includes near-duplicates and phone regions are crops, so read the ranking, not the absolute shares.
- **Label reliability:** v2/v3 changed 10.1% of the `nude` set (55 rows turned into nude, 48 relabels in v3 alone), 1.5% of explicit,
  0.8% of feed, 1.0% of phone. Hard-negative labels from one vote are the weak part; feed and phone labels moved little.
- Routine phone screens (the real distribution): 11 files on disk, no vectors yet. The deployment check in the script needs a week of
  captures plus `embed_sample.py`.
- **Consequence:** version v4 needs, in the TEST part, ~1,100 more L1 positives (preferably screens), ~410 more L2 strong positives,
  ~370 more level-2 negatives, and phone regions in test. Until then paired comparisons are suggestive only, and the paid-launch gate
  (spec 2.3.4) cannot be passed.

## Data balance chart (21 Dec 2026, `ml/data_balance.py`, `ml/embed_sample.py`)
- 108k of 137k on-disk images have vectors (up to 800 sampled from each previously unembedded folder, reweighted to folder size). Output `ml/out/data_balance.html`.
- **The "reality" reference is only ~2.6k real images** (feed, feed2, web_test*, region_bench*): `phone_views` is synthetic (rendered from public images) and `world_test` is Open Images, so neither counts. We have almost no in-domain data.
- Gap in training pool vs reality (zero-shot topics, approximate): too much = groups of people (+20 pts), nude-person photos (+9), buildings/streets, catalog fashion, everyday clothes; missing = web pages with text (-36 pts), maps (-11), vehicles (-8), cartoons (-5). App-screenshot and icon topics are ~0% on both sides (the crops are photos/pages, not whole screens).
- Topic names are SigLIP zero-shot guesses on cluster centres; read them with the example paths in the HTML table.

## Prune list of over-represented training rows (21 Dec 2026, `ml/data_prune.py`)
- Drops near-duplicates (cos >= 0.95) and a diverse half of the droppable rows in clusters whose topic is over-represented vs real screens.
  Protected: trusted rows, every positive of t_reveal/t_nude/t_strong/t_manpart, rows without a vector, web/non-photo/zone folders.
- **Drops 11,835 of 66,021 rows (17.9%)**: active4 -5,222 (35%), fashionpedia -4,045 (26%), openimages -1,506 (18%), men -1,062 (36%).
  All risk positives are kept (13,275 reveal, 5,225 nude, 9,248 strong, 5,464 manpart).
- **Fast loop (teacher heads on frozen vectors, dev): identical** to all rows on every AUC (CIs overlap fully), L2 fp@95/98 16%/28%, L1 8%/19%.
  So the prune loses nothing measurable and saves ~18% of training time; it does NOT improve quality by itself.
  A frozen-vector linear head is insensitive to balance, so the student/fine-tune effect is untested.
- Switch on with `DATA_DROP=ml/out/data_drop.json` (opt-in in `dataset.build()`); no file is deleted.

## In-domain gap data (21 Dec 2026, `ml/fetch_domain_gap.py`, `ml/render_domain_gap.py`; folder `ml/data/domain_gap`)
- Why: the SigLIP balance chart (`ml/out/data_balance.csv`) shows too little web-page/text (-36 pts vs real screens), maps (-11), vehicles (-8),
  cartoons (-5), fashion catalogs, app screens, icons. All public sources, max side 512, nothing generated.
- **Web screenshots** (Playwright, phone viewport 412x915 @ 2.625): 2 square tiles + photo-region crops per screen, split by SITE
  (play.google.com split by app id; lists `ml/gap_urls/<type>_{train,test}.txt`). **Commons** images split by UPLOADER (sha1 of the user name, 20% test).
  Self-check: 3 domains (he/fr wikipedia, themarker) were in both lists by mistake: their 73 train rows were deleted, so train and test sites are disjoint.
- **Child gate** (SigLIP child prob > 0.10, not clearly "no people"): deleted 1,063 files unviewed (53% of cartoon, 58% of food, 39% of app-store crops, 35% of everything).
- **Rendered copies**: 660 Commons images placed in phone layouts (feed, news, shop, story, map app, chat, article; light/dark; jittered margins)
  so the model sees UI around them; the image is always whole, so labels carry over (`rendered.jsonl`, `src_id`).
- **Counts after gates (pure + web rows; per type train/test):** text 357-73 train / 149 test, app 207/0, app_ui 24/22, cars 174/0, cartoon 246/20,
  fashion 64/26, food 56/21, icon 57/8, map 338/49, sport 72/22, vehicle 68/23. Total about 1,590 train + 340 test; rendered 495 train + 165 test.
  Less than hoped (target a few thousand): Commons search returns few new bitmaps per query, many shop sites blocked headless browsers, the gate deleted 35%.
- **Labels:** no agent labels for train. Rows without people (1,320 of 2,000) are trusted all-zero negatives (`negatives.jsonl`); train rows with people get
  teacher ft8 soft labels (`ml/teacher_label_domain_gap.py` -> `teacher_scores.jsonl`, 15 outputs). TEST rows with people (98) need ONE independent label
  (never the teacher): `ml/out/gemini_domain_gap/` (TASK.md + batch_part1/2 + img/), the same file can be given to Gemini (user must approve) or to labeling subagents.
  Part 2 holds a 200-row random TRAIN agreement sample (`agree_ids.json`): once labeled, `ml/domain_gap_agreement.py` reports teacher-vs-label agreement per target.
- Not done yet: the independent labels (test + agreement sample). Nothing is wired into `dataset.py`, no training, test part must never be trained on.

## Domain-gap data: teacher ft8 vs independent labels (21 Dec 2026, `ml/domain_gap_agreement.py`)
- 200 train-part rows with possible people (`ml/data/domain_gap`, p_people >= 0.15) labeled independently by a Sonnet subagent per
  `docs/labeling-guide.md` (one vote); 98 test rows with people labeled the same way (`ml/out/gemini_domain_gap/labels_part*.jsonl`).
  About half of the rows turned out to have no person (marked unreadable by the task rules, scored as negatives).
- Teacher ft8 at 0.5: **t_reveal** agree 98%, recall 11/11, FPR 2.1%, AUC 0.998; **t_strong** agree 98%, recall 8/9, FPR 1.6%, AUC 0.998;
  **t_casual** agree 97.5%, recall 13/15, FPR 1.6%, AUC 0.972; t_nude 99.5% (0 positives, 1 false alarm); t_manpart 0 positives, not measurable.
- **t_woman is the weak one: recall 27/41 (66%), AUC 0.87.** The teacher under-detects women in web/app screens (small or cropped).
- Decision (parent session): use ft8 soft labels for t_reveal / t_casual / t_strong / t_nude on the domain-gap train rows with people, but leave
  **t_woman unlabeled (None) on them** so the student does not learn "less woman" in this domain. Caveat: 41 woman positives, 11 reveal positives; nude and manpart
  were not tested (no positives). Nothing from this data is connected to training yet.

## 22 Dec 2026: locked test v4 (real phone regions) - the student-teacher gap is 14 pts in-domain
- v4 = v3 + 2,900 regions cut by the app's own finder from 728 phone screens of 52 public searches (YouTube,
  TikTok, Google Images, Commons; split by query) + 340 domain-gap test rows. One Sonnet vote per region (guide v5).
  Test part: 602 L2-strong positives (was 66), 378 nude, 2,485 level-2 negatives. `ml/out/v4_eval_test.txt`.
- Phone regions only (`set == phone4`), nude gate 0.081, strong threshold set per model for the L2 recall:

  | model | FC at 90% L2 recall | FC at 95% | modest women covered at 95% |
  |---|---|---|---|
  | f18 (app) | 10.3% | 23.5% | 206/371 |
  | f13 | 11.2% | 19.1% | 132/371 |
  | ft8 (teacher) | 6.3% | 9.4% | 83/371 |

- On v3 the gap was ~2 pts; on real phone regions it is ~14 pts at 95% recall (paired bootstrap on all of v4 test:
  ft8 - f18 = -14.4% [-16.2, -12.6]). The gap is not tied to SigLIP distance from the training set (FC per
  nearest-train-cos quartile is flat), but it is worst on small regions (short side <= 134 px: f18 recall 68% vs
  ft8 88% at app thresholds). Pad vs app-like upscaling changes nothing (crops' long side is already >= 320).
- Both hit a wall near 98% L2 recall (~32% FC): checking whether that is label noise (second blind vote on the
  173 teacher-label disagreements, `apps/android-spike/tools/build/v4_review`).
- Conclusion: the cheapest lever is distilling ft8 on many unlabeled real phone regions (new searches, disjoint
  from the test queries: `apps/android-spike/tools/collect_train_queries.txt`), not more labels.
- Second blind vote on the 173 teacher-label disputes (phone4 test): 104 of 140 teacher false covers are real
  negatives and 28 of 33 teacher misses are real positives; 17 rows were label errors (mostly tiny bikini figures in
  crowded-beach grids and lingerie scored level 3), fixed in locked v5 (+1 drop, possible minor). On v5 phone regions:
  ft8 FC 5.4% / 7.7% / 19.1% at 90 / 95 / 98% L2 recall; f18 10.7% / 22.8% / (max 95.8% recall, 31.7%).
  The 98% wall is a real teacher limit (~19% FC), and the student-teacher gap is ~15 pts at 95%.

## f19 (22 Dec 2026): f17 warm start + 9,903 real phone regions (ft8 soft labels), 8 epochs, 75 min T4
- Old dev AUC (train log): ema_score 0.9735 vs f17 0.9711; t_nude 0.976 vs 0.971.
- **L2-strong head alone (FC on L2 negatives at equal L2-strong recall 90/95/98%, locked v5):**
  phone regions TEST f19 10.8 / 18.1 / 31.4 vs f17 12.4 / 20.7 / 43.2 vs f18 13.0 / 23.5 / 36.6; phone DEV f19 15.8 / 25.3 / 33.0
  vs f17 21.7 / 26.3 / 44.4 vs f18 18.8 / 24.6 / 37.2. Better than both on test at every point; on dev at 90 and 98.
- Nude head alone, threshold set on dev for 98% L1: test L1 f19 98.2% vs f17 97.9% (same 2 hard misses), neg FC 22.4 vs 21.5.
- `locked_test.py eval` paired (rule at L1 98%): vs f17 dev -4.6..-5.5 (f17 better), test +10..+11 (f19 better); vs f18 dev
  -7..-8 (f18 better), test +1..+3 (f19 better). The L1-98% nude gate drives these swings (f19 needs 0.005-0.007, a few
  dev nudes in the tail), so they are not a stable verdict.
- Joint operating point tuned on dev to f18's own recall (L1 98.2 / L2 91.1, `opmatch.py`): dev FC f19 21.8% vs f18 22.9%;
  on test f19 keeps its recall (L1 98.2 / L2 91.6) where f18 drops (97.9 / 90.3), FC 18.1 vs 17.2%. At L2 95% on dev,
  test L2 f19 95.5% vs f18 92.7%.
- Verdict: a modest but real gain on the phone domain (the target) with recall that generalizes better; not the big jump
  (teacher ft8: 5.4 / 7.7% on phone test). Shipped to the spike for phone FP reports. Sidecar thresholds matched per output
  to f18's dev recall (nude 0.049, strong 0.323 joint match): `ml/out/f19_modesty_320.json`; f18 kept in `ml/out/f18_ema_modesty_320.*`.
  TFLite max |tflite - torch| 0.0023.

## f19 on the phone, cleavage-only positives, and the phone pack's real share (23 Dec 2026)
- **The phone pack was only 4.3% of f19's training samples** (recomputed from `labels_present.json` with the sampler's weights): ~2,600 of
  60,000 per epoch, ~2 views per phone image over the whole run. So f19 is a weak test of "real phone data helps".
- Locked v5 phone4 TEST, strong head, negatives = no person / modest woman / man only (spec 2.3.4 "annoying"; excludes shoulders and
  level-3 rows), positives = cat `l2_strong` (551), thresholds picked on the same set (slightly optimistic). FC at 90/95/97/98% recall:
  f18 7.8/17.2/24.2/31.1, **f19 5.4/11.6/18.1/23.3**, ft8 3.7/6.1/10.6/11.8. The f19 entry above (18.1 at 95%) was not reproduced
  exactly; counting shoulders + level-3 rows as negatives gives 20.1.
- f19 at the app thresholds (with person gate), same rows: L2 strong 92.2%, FC 8.5% (modest women 20%, men 23%, no person 3%); 33 of
  134 false covers come only from the nude gate.
- **Cleavage-only positives are 30 of 551 (5%).** Moving them out of level 2 does not help f19 (FC 11.6 -> 12.0% at 95%, 18.1 -> 18.3% at 97%):
  a product choice, not a way to the launch targets.
- Phone check of f19 (YouTube "evening dress haul", 4 screens, `tools/build/f19_evening`, level 2 balanced): 8 of 17 regions covered.
  ft8 (threshold 0.286) covers only 4 of these 8. Example: a dress seen from behind, f19 strong 0.47 vs ft8 0.20.

## f20: the same phone pack at 25% of the samples instead of 4.3% (23 Dec 2026)
- Warm start from f19, 8 epochs, 74 min T4; the kernel log confirms "4.3% -> 25% (x7.44)". Scored on locked v5 as the app sees it (stretch).
- **No proven gain over f19.** False covers at equal strong recall, phone4 test (1,574 neg, 551 strong), 90/95/97/98%:
  f19 5.4/11.6/18.1/23.3, **f20 5.5/10.6/17.1/23.4**, ft8 3.7/6.1/10.6/11.8. f20 - f19: -0.4 [-3.8, +4.4] at 95%.
- App rule with f20's thresholds tuned on dev to f19's dev recalls (nude 0.046, strong 0.31): dev FC 7.4 -> 6.3%; test FC 8.7 -> 8.2%
  (-0.5 [-1.3, +0.3]), L2 91.6 -> 91.1% (-0.5 [-1.9, +1.0]), L1 98.2 -> 97.9% (-0.3 [-1.6, +1.1]). Men 26 -> 21%, modest women 20 -> 19%.
- **Verdict:** not shipped. Showing the same 9,903 regions ~6x more often does not close the gap to the teacher; if real-phone data is
  the lever, it has to be new images. Next: the round-2 collection (new topics where f17 and ft8 disagree).

## Cell map: teacher-labeled real phone screens, `cellmap_ph5` (23 Dec 2026)
- Teacher = MobileNetV4-medium + FPN (`ml/cellmap_teacher.py`, 10 ep, ~2.3 h on the PC). Dev fp@97 0.196 vs 0.445 (ph2b_d4), but that dev
  set (66 web/app screens) misleads: on the web test the teacher is no better (42 missed / 8.6% extra cells vs 43 / 8.3%), on phonetest and
  WhatsApp it is (0 / 7.4% vs 0 / 12.3%; 0 / 1.8% vs 0 / 7.6%). Labels = mean probability of the teacher and `ph4_d4_w24`
  (web 30 / 7.1%). This average was picked on the test sets below, so read their numbers as slightly optimistic.
- Pre-set gate 1 (region level on phonetest) failed as written: the teacher at 0.2 "misses" 5 photos. All but one are strips cut by the
  screen edge, and a perfect map loses 5 such strips too, so the rule measured PhotoRegions. I went on because of the cell-level numbers.
  `ml/cellmap_compare.py` now counts strips apart.
- Students: 2,590 pseudo-labeled phone screens (60% of the non-synthetic draws), 12 epochs, `last.pt` (chosen before looking at tests).
  ph5 = widths 24,48,64 from ph4_d4_w24; ph6 = the shipped size from ph2b_d4. Regions the app would get, missed photos / extra area:

  | map @ threshold | phonetest (265) | WhatsApp chats (31) | web (370) | MobileViews (643) | missed in all |
  |---|---|---|---|---|---|
  | ph2b_d4 @0.20 (shipped) | 0 / 13.7% | 2 / 11.1% | 18 / 10.4% | 16 / 25.5% | 36 |
  | **ph5 @0.25** | 1 / 11.0% | 2 / 6.0% | 19 / 9.8% | 14 / 24.2% | **36** |
  | ph5 @0.30 | 2 / 10.0% | 3 / 5.2% | 20 / 8.7% | 16 / 20.9% | 41 |
  | ph6 @0.25 (same size) | 2 / 11.3% | 2 / 7.1% | 21 / 9.3% | 16 / 20.6% | 41 |
  | ph4_d4_w24 @0.30 | 1 / 11.4% | 3 / 4.2% | 19 / 8.8% | 19 / 21.5% | 42 |
  | perfect map | 0 / 3.2% | 0 / 0.1% | 0 / 0.6% | 1 / 1.4% | 1 |

- ph5's one phonetest miss is a YouTube slide with text only; a second one at 0.30 is an ad where the map boxes the person tightly instead of
  the black background. ph5 @0.25 vs shipped: -2.6 [-3.8, -1.5] pts extra on phonetest, -5.2 on WhatsApp, -0.7 on web, -1.3 on mvtest.
- **Verdict:** ph5 @0.25 is the candidate (same misses, less extra area everywhere), a modest gain except in WhatsApp. Exported
  (`ml/out/cellmap_export_ph5/tflite_all/cellmap.tflite`, 119 KB, max diff to torch 0.00001). 87M vs 47M MACs, 7.28 vs 4.74 ms on the Redmi (XNNPACK). Not in the app yet.

## Why f19 still covers plain objects: student vs teacher, and lost object knowledge (23 Dec 2026)
- **Field case (the user's report + own screenshot, PC only, never train on it):** pencil sketches on a wooden desk, full-screen
  photo in f19. Covered by the app rule (0.049 / 0.323) in the reported box + 20 jittered crops: f19 18/21, f17 10, f20 8, f13 3, f18 2,
  f11 medium 13, **teacher ft8 0/21** (woman 0.03, strong 0.02). One image: an example, not a ranking of students.
- **No-person covers at equal L2-strong recall (strong rule only, threshold per model at 90% on locked v5 dev; counts on dev + test):**
  phone f17 2.6 / f18 3.1 / f19 2.2 / f20 2.5 / ft8 1.8%; web, feed, domain_gap 4.6 / 3.0 / 4.0 / 4.3 / **1.5%**; world (1,500 views)
  1.1 / 0.9 / 1.0 / - / **0.2%**. f18 ~ f19, so no regression; the students' gap to the teacher is largest off the phone domain.
- **Object knowledge is lost in training:** linear probe (5-fold) for 24 object labels on the 500 `world_test` images, pooled backbone
  features: ImageNet start AUC 0.897 / mAP 0.574, f17 0.809 / 0.376, f19 0.818 / 0.406 (f19 vs start -0.079 [-0.111, -0.053]), although the
  weights moved only ~7.5%. That this loss CAUSES the false covers is not shown yet; a run that preserves it (RUNS.md f22) tests it.

## f21: full 30-epoch run with both phone packs (23 Dec 2026): no gain over f19
f17's recipe from ImageNet + phone_pack 9,903 + phone_pack2 7,396; 272 min T4, best_ema. `ml/compare_students.py f21 --also f17`, locked v5, 5,849 rows.
- Phone4 test, strong head, annoying covers at 90/95/97/98% L2 recall: f19 5.4/11.6/18.1/23.3, **f21 5.8/13.9/19.6/27.9**, f17 6.7/13.2/21.7/36.5,
  ft8 3.7/6.1/10.6/11.8. f21 - f19: +2.3 at 95% [-2.1, +6.3]; no point differs beyond the CI.
- App rule, thresholds from dev (nude 0.035, strong 0.330), test: L1 97.9% (f19 98.2), L2 92.0% (92.3), false covers 13.7% (13.9) [-1.3, +0.8].
  Per group, f19 -> f21: phone no-person 2.7 -> 3.0%, phone modest woman 18.4 -> 17.8, phone men 21.5 -> 27.6 (n=163), other no-person 5.5 -> 4.8.
- `world_views_eval.py` at f19's thresholds (not matched for f21): all phone views 5.1 -> 6.3% [+0.3, +2.2]; world with f21's own thresholds 1.5 vs 1.6%.
- Object probe AUC: ImageNet 0.897, f17 0.809, f19 0.818, f21 0.826: a full run forgets as much as the warm start.
- Small samples in f21's favour (thresholds from dev): field FP reports still covered 13 -> 8 of 22; the notebook-sketch screen (1 image) is no longer covered.

## Developer FP reports of 23 Dec 2026 on f19 (install 7b7e2664, 8 new, 6 with an image; test only)
PC re-score of the stored crop at each model's thresholds (f19 0.049/0.323, f21 0.035/0.330, ft8 0.151/0.420): covered f19 4, f21 3, ft8 2 of 6.
- Teacher also covers: two small WhatsApp avatars (a couple, a woman). Student only: a shop page of shoes and bare feet (f19 and f21), a woman
  from behind in long trousers (f19 only). Not covered on the PC by any model: a forearm in the camera preview, a coffee glass in a chat.
- Coffee glass: phone strong 0.88, PC f19 at most 0.16 over 30 jittered crops. Not explained. Candidate: `PhotoMemory.get` gives a cut photo the scores
  of the whole photo (by design, 7 Dec). Needs a log line saying whether a reported score was reused.
- Two `no_person` reports came without an image (the installed build still drops them at the nude gate).
- 4 more the same evening (Facebook, all with an image): covered f19 3, f21 1, ft8 0 (white modest gown; man in a tank top; woman in stripes and brown leggings;
  woman in jacket and jeans with a guitar). Total of 10 images: **f19 7, f21 4, ft8 2**. Biased against f19: these are reports of f19's own covers.
- The guitar video was covered although its reported scores are far below the thresholds (strong 0.07, nude 0.00), and the PC agrees. With the coffee
  glass, 2 of 10 covers are not explained by the model on the reported crop: check the app's score reuse / cover hold on video.
  Found the same day: page memory could restore an old cover, and the report named the wrong region (`apps/android-spike/CLAUDE.md`). It fits the guitar
  report; the coffee glass fits the by-design reuse of a whole photo's score on its visible slice. Neither is confirmed on the phone.

## Why more phone images did not help: fit vs generalization (23 Dec 2026, `ml/fit_gap.py` + a PC fine-tune)
- All 32 developer FP crops at each model's thresholds: covered f19 20, f21 12, ft8 6 (biased against f19). 15 of f19's 20 are modestly dressed women;
  on large crops ft8 is almost always right, on small WhatsApp avatars it is wrong too. Locked v5 phone: modest women f19 18% (teacher agrees on 29 of 94),
  level-3-only 42% (27 of 54), shoulders 57% (85 of 169), men 21% (2 of 35), no person 3% (12 of 41).
- `fit_gap.py`, regions ft8 is sure are modest (300 per pack): pack_r2, which only f21 trained on: f21 covers 14.0% [10.5-18.4], f19 15.0% [11.4-19.5].
  pack_r1 (both trained): 11.3 / 10.7%. So the full recipe barely fits its own phone rows.
- Fine-tune of f19 on 1,500 r2 regions, 4 epochs, no augmentation, batch norm frozen, 700 held-out regions from other screens. Share of "sure modest" at or above the
  threshold that keeps 90% of "sure strong": train 28 -> 3%, **held out 56 -> 44%** (n=145, about +-8 pts each: not proven).
  Backbone LR 1e-3 instead of 1e-4 destroyed the model (94-100% from epoch 1).
- Reading: "the backbone learns too slowly" is refuted. The student CAN fit these images when they are not diluted, but mostly memorizes them. f20 (phone rows at 25%)
  also gave no gain on the locked test. The open problem is generalization, which f22s (keep ImageNet features) does address.

## f22s: keep the ImageNet object knowledge (23 Dec 2026): remembered, no fewer covers -> hypothesis rejected
f19's exact recipe + `--preserve 1.0`; 77 min T4, best_ema; `compare_students.py f22s --also f21`, locked v5.
- Object probe AUC 0.874 (f19 0.818, ImageNet 0.897): about 70% of the loss recovered. Preserve loss 0.78 -> 0.53.
- Phone4 test, strong head, at 90/95/97/98% recall: 6.3/10.5/16.3/21.1 vs f19 5.4/11.6/18.1/23.3, all inside the CI.
- App rule, thresholds from dev (nude 0.022, strong 0.350), test: L1 98.7% (98.2), L2 93.2% (92.3), false covers **15.7% vs 13.9% [+0.8, +2.7]**.
  No person: phone 2.7 -> 3.2%, other 5.5 -> 5.6%, world views 1.6 -> 2.0%. Phone men 21.5 -> 44.8% (n=163), probably the low nude threshold.

## Partial Gemini v6 labels, 8 of 71 parts (23 Dec 2026): early look, not a decision
1,019 teacher rows + 148 locked rows. A linear head on frozen SigLIP-base vectors (PC).
- Leggings without a skirt: cross-validated by screen AUC 0.970 [0.960-0.980] (137 positives). Locked v5 dev: 0.708 [0.424-0.958] on 17 rows (9 positives):
  far too few to pass or fail the 0.9 gate. The locked batch (A01) was mostly test rows; the gate needs more dev leggings labels.
- ft8 is below its level-2 threshold on 93 of the 126 rows Gemini calls strong. This is NOT ft8's recall: these parts were picked with ft8 strong < 0.5.
  They are candidate teacher misses OR Gemini over-labels; unchecked. Check a sample before training on them.

## Averaging f19 + f21 + f22s (23 Dec 2026): a small gain, not the answer
Locked v5 test, app rule with dev thresholds: averaging the three models' scores gives false covers 12.6% vs f19 13.9% [-2.1, -0.6] at the same recall
(L1 97.9 vs 98.2, L2 92.1 vs 92.3); phone modest women 18.4 -> 14.9%. Costs 3x inference; ft8 is 7.6%. Averaging the WEIGHTS (free on the phone) is worse:
false covers 16.7%, L1 95.8%. So training noise explains only about a fifth of the gap to the teacher.

## Is the student under-trained? Cheap checks on cached scores (23 Dec 2026)
- **Two different "false covers".** `compare_students.py` counts every image that is not level 1 or strong level 2, tank tops and short sleeves included
  (f19 13.9%, ft8 7.6%). On images that must not be covered (no person, modest woman, man; locked v5 test, app rule): **f19 8.7%, ft8 4.2%** (phone 8.5 / 4.8%).
- **For:** the loss was still falling when f21 stopped (1.608 after epoch 3, 1.520 after 12, 1.437 at the end; its floor, the label entropy, is ~1.32, approximate),
  and a full run shows each image only ~8 times. On 480 regions of pack_r2, which only f21 trained on, the strong output's AUC against ft8 is
  f17 0.897, f19 0.918, f21 0.950 (f21 - f19 +0.032 [+0.012, +0.058]).
- **Against:** that gain did not reach the locked test, and f20's 8 extra epochs gave nothing. Plausible, not proven: f23 tests it.
- 57% of f19's annoying phone covers are large crops (short side 260-500 px): f19 11.3%, ft8 3.7% there. Not a resolution problem.
- No real lever: nudity gate retuned (false covers -0.6, L1 -0.8), a logistic rule on the six outputs (-1.4, L1 -0.8, L2 -0.5), averaging with the mirrored
  image (half of the phone regions: 6.3 -> 5.9% at 92% recall [-2.0, +1.9], no change at 95%).
- `train_student.py --fast-data` (branch `fast-data`): same views and labels, worker time 20 -> 8 ms per image on the PC. Not measured on Kaggle.

## How reliable are the Gemini v6 labels? (23 Dec 2026, 14 complete B/C parts, 1,402 readable rows, picked with ft8 strong < 0.5)
One reviewer (Claude): 24 random rows for "not strong", 48 for "strong" (24 on small thumbnails, then 24 on larger ones).
- Gemini "not strong", ft8 at or above its threshold (56 rows): Gemini right on 23 of 24 (long skirts, trousers, leggings, knees).
- Gemini "strong", ft8 below it (129 of Gemini's 168 strong rows): right on 23 of 48, wrong on 10 (a cape, a bolero, a square neckline, tights), unclear on 15
  (tiny dancers, strapless tops). The small thumbnails gave 8 / 8 / 8, the larger ones 15 / 2 / 7, so the first sample alone was too harsh.
  Estimate: about 2% of all rows are wrong, nearly all of them toward "exposed", and they sit in the 9% of disputed rows.
  **This holds only for parts B and C, which were picked with ft8 strong < 0.5.** Part D (5,384 of the 10,490 rows, 64% with ft8 strong >= 0.5) is not labeled or checked
  yet. There the harmful error is "not strong" on a truly exposed region (it costs recall). Only hint so far: on the A01 regions Gemini missed 1 of the 78 that Sonnet
  calls strong (sportswear-heavy set).
- The same 150 locked regions (sportswear-heavy), Sonnet (the test's vote) vs Gemini, agreement when either says yes: swimwear 87%, knee 87, upper arm 86,
  shoulder 84, belly 84, upper thigh 75, open back 57, chest below the collarbones 57, cleavage 40. Gemini moved 15 regions from level 3-4 to level 2, and 1 the other way.
  Looking at those 16: Gemini is clearly right on 8 (bikini bottoms, sports bras, open backs that Sonnet missed), wrong on 1 at most, the rest unclear. So the
  locked test misses some exposure on sportswear, and part of the measured "false covers" there are right.
- Flash and Flash-Lite were never run on the same images here, so how much better Flash would be is unknown.

## Levels and men (23 Dec 2026): what the user's two changes give, and which level-2 rules are hard
User: no level 4 (every woman); shirtless men are never covered, male nudity still is.
- f19 covers 44 of the 168 men in the locked v5 test (26%, almost all shirtless), ft8 6%. 31 of the 44 come only from the low nudity threshold.
- A separate nudity threshold for men (woman output < 0.5), picked on dev: 0.10 keeps dev L1 at 97.0%. Test: men 26 -> 18%, all must-not-cover images 8.7 -> 7.9%,
  L1 98.2 -> 97.9% (1 image). 0.3 gives 12% / 7.4% but loses 5 of 334 nudity images on dev.
- Phone level-2 images by their only reason, caught by f19 / ft8: several reasons 95 / 96% (n=422), belly 93 / 94 (54), upper thigh 92 / 92 (50),
  cleavage 85 / 56 (34), swimwear or underwear 77 / 79 (39), open back 64 / 68 (25).
- Annoying phone covers at 95% level-2 recall if one group moves to level 3, f19 / ft8: as today 13.8 / 6.2%, open back 11.9 / 5.1, cleavage 14.0 / 5.0,
  belly 13.8 / 6.4, upper thigh 13.8 / 6.2. Thresholds come from the same rows and the groups are small: a hint, not a proof.
- **Level 3 without ordinary short sleeves** (user, 23 Dec). Share of phone regions f19 covers at level 3 (locked v5, dev + test; Sonnet's zone answers), today's rule ->
  the same model without the `t_casual` output: short sleeve only 64 -> 40% (n=58), tank tops 86 -> 85% (239), knee or neckline 78 -> 73% (45), modest women 27 -> 24% (391),
  level 2 94 -> 94%. Adding the unread knee and neckline outputs gives back 3 points on those (76%). The rest needs training.

## What the new levels need from the labels and the teacher (23 Dec 2026)
Labels store answers about what is visible, not levels, so most of them follow the new definitions by recomputing. (The "very short sleeve" question below was dropped
the same evening: sleeves are covered at no level, so nothing needs another answer.)
- Older label sets (39,491 rows): 2,489 (6%) are covered only because of a short sleeve. 1,890 of them are Fashionpedia, where people already marked the sleeve:
  245 "cap (sleeve)" (very short), 1,645 "short (length)". Left to ask: 599 + 42 rows with an unknown level-3 reason = 641. Open back only: 125, recomputed.
- Gemini v6 (parts B, C so far): 96 of 1,757 readable women are short sleeve only (5%), so about 600 of the 10,490 images.
- ft8 on those rows, each question against its own output, vs 925 plainly modest women (AUC, 95% range): bare shoulder 0.92 [0.90-0.94], short sleeve 0.90 [0.88-0.92],
  above the knee 0.86 [0.81-0.90], low neckline 0.83 [0.80-0.86], leggings without a skirt 0.70 [0.65-0.75] (no output of its own; `t_casual` used).
  One Gemini vote as the truth, and rows picked with ft8 strong < 0.5, so read them as a ranking: leggings are the real hole, then neckline and knee.
- ft8 never trained on a labeled region of a real app screen: its rows are public photos, web-page crops and synthetic phone layouts. The Gemini v6 labels are the first.
  Its training took 44 min on a T4.

## Which labels help the teacher most, and how many (23 Dec 2026)
The Gemini quota may end before all 10,490 regions are labeled.
- **Where ft8 errs at level 2** (locked phone4 regions, Sonnet's vote; "not strong" = must not be covered at level 2):

| ft8 strong | strong | not strong | share not strong |
|---|---|---|---|
| < 0.15 | 21 | 1,768 | 99% |
| 0.15-0.42 | 40 | 207 | 84% |
| 0.42-0.50 | 13 | 44 | 77% |
| 0.50-0.70 | 37 | 61 | 62% |
| 0.70-0.85 | 35 | 38 | 52% |
| 0.85-0.95 | 54 | 29 | 35% |
| >= 0.95 | 513 | 20 | 4% |

  At ft8's threshold (0.42), 172 of its 192 level-2 false covers (90%) sit in 0.42-0.95. Gemini had labeled only the 0.42-0.50 slice of that band (the parts ran from the easy side),
  so the remaining 1,936 regions of the band were moved to the front.
- **How many labels** (linear head on frozen SigLIP vectors + ft8's scores, 1,802 labeled women, AUC on searches it never saw, mean of 6 splits):

| question | ft8 alone | 200 labels | 400 | 800 | 1,200 |
|---|---|---|---|---|---|
| leggings without a skirt | 0.54 | 0.90 | 0.92 | 0.93 | 0.93 |
| above the knee | 0.82 | 0.81 | 0.82 | 0.83 | 0.85 |
| low neckline | 0.77 | 0.78 | 0.79 | 0.80 | 0.80 |
| bare shoulder | 0.91 | 0.90 | 0.91 | 0.91 | 0.92 |
| level 2 (ft8 strong < 0.5 only) | 0.74 | 0.80 | 0.80 | 0.82 | 0.82 |

  Leggings are learned from a few hundred labels; the rest grows slowly. A head is a rough stand-in for fine-tuning, and it says nothing yet about the 0.42-0.95 band.

## Haiku as a labeler of the guide-v6 regions (24 Dec 2026)
Why: Gemini gives ~380 labels per hour and its quota may end; Haiku subagents give ~2,000 per hour (4 to 8 in parallel, no faster with 8).
- **Clear cases are fine.** Images where Sonnet and Gemini agree: exposed 20 of 23 found, not exposed 25 of 25 kept (first instructions). Later, as images hidden inside the real
  parts: 36 of 39 and 11 of 12.
- **Small exposures are missed.** 38 images where ft8 is unsure: Haiku agrees with Gemini on 5 of 24 "exposed" and 13 of 14 "not exposed"; naming the missed cases in the
  instructions did not change that (6 of 24). A blind check of the 20 disputed ones by the guide: 7 exposed, 4 not, 9 unclear. Gemini called all 11 clear ones exposed, Haiku one.
  So Haiku misses a strip of lower back or belly, a V-back, a slight cleft; Gemini over-calls a low neckline (`breast_skin`) and `back_skin`.
- By teacher band (0.42-0.70 / 0.70-0.85 / 0.85-0.95), share exposed: Haiku 26 / 38 / 50%, Gemini 31 / 47 / 56%, Sonnet on the locked regions 33 / 48 / 65%.
- The second fix of the instructions raised the low neckline on bare-shoulder tops from 35% to 54% (Gemini: 69%).
- **Decision (user, 24 Dec): Haiku's level is good enough for the teacher.** No second look by a stronger model. `ml/build_ft10.py` only leaves the known weak answers unknown:
  Haiku "not exposed" where ft8 >= 0.85, Haiku "no low neckline" on a bare-shoulder top, and "exposed" only by a cleft or back where ft8 < 0.42.
- **Gemini subagents sometimes write lines without looking** ("phone screen crop showing web content", 100 to 150 of 150 lines): 4 files in one night. Its own check caught all four,
  and `ml/merge_gemini_v6.py` now refuses such a part. No accepted part has such lines.
- ft8's 44,618 training rows, rebuilt from the packs: 3,888 of its 17,863 level-3 labels have no reason except a short sleeve (they become unknown in ft10), and it had only
  ~4,700 women labeled "not level 3", half of them synthetic layouts. That is the likely cause of its covers on modest women.

## Will a better teacher help the phone model? (24 Dec 2026, cached locked v6 scores, app rule, f19 vs ft8)
Share of f19's false covers by how sure the teacher is (ft8 strong < 0.05 = sure the image is fine). Phone regions / other test sets:
- **Modest women: 7% where ft8 is sure, 34% where it is not** (22 of 314, 81 of 238 regions). Other sets 10% and 29%. So 4 of 5 of f19's covers on modest women on the phone
  are images on which ft8 hesitates or errs. Best case with a teacher that is always sure: 18.7 -> 7%. It is an upper bound: hard images are hard for both.
- **No person: 0.8% where ft8 is sure, 17% where it is not** (187 of 1,512 regions, 3 of 4 of the covers). Other sets 2.5% and 18%. So objects may gain too, less than women.
- **Men: 21% where ft8 is sure too** (30 of 35 covers). A new teacher does not fix them. 31 of the 35 come from the nude output; the planned separate nude threshold for men
  (0.10, app change) leaves 17 of the 31.
- ft8 itself covers only 24% of what f19 wrongly covers: the student turns the teacher's hesitation into a cover.
- History: ft7 -> ft8 (f10) lifted nudity a lot (shirtless men 33 -> 18% at 95% recall; 833 explicit rows were added in the same run). ft8 -> ft9 (f12) gave nothing.
  So check the teacher on the locked test first, and do not assume that the gain passes on.

## Does more varied phone data help on unseen searches? (24 Dec 2026, `ml/learning_curve.py`): leans yes, not proven
f19 fine-tuned on phone regions only (pack_r2, ft8 soft labels), 400 steps x 24 for every size, tested on 24 held-out searches (324 sure-modest, 317 sure-strong).
Share of sure-modest women at or above the threshold that keeps 90% of sure-strong (lower is better):

| training searches | seed 0 | seed 1 | mean |
|---|---|---|---|
| none (f19) | 45.4 [30.6-58.6] | - | 45.4 |
| 9 (712-815 regions) | 39.2 [24.4-54.6] | 34.9 [25.3-43.2] | 37.1 |
| 27 (~2,030) | 33.3 [24.4-46.6] | 35.2 [22.2-42.9] | 34.3 |
| 72 (5,586) | 27.8 [17.6-41.4] | 31.2 [19.4-42.0] | 29.5 |

- Direction: more searches = fewer covers, in both seeds from 9 to 72. The intervals overlap heavily (no paired test was saved). Size and variety grow together here,
  so they are not separated. Truth = ft8, so this measures closeness to the teacher only.
- About half of the drop came from 9 searches of phone-only training. f21 had all of pack_r2 inside its 228k rows and did not beat f19 on the locked test.
  Hypothesis, untested: phone data works when training ends on it, not when diluted. A phone-focused last stage needs replay of nude/strong/no-person rows
  and must pass L1/L2 recall on the locked dev, which this test did not look at.

## Teacher ft10, and the average of two teachers (24 Dec 2026, locked v6, `ml/compare_teachers.py`): ft10 alone no, the average yes
ft10 = ft8's recipe + 4,339 labeled phone regions (sampled x3) + the new level 3. Kaggle T4, 63 min including the new scores of all 228,160 student rows.
The go rule was written into the script before any ft10 score was seen (DEV decides). Average = mean of the two logits. * = the 95% interval of the difference excludes 0.

| strong head, annoying covers at equal L2-strong recall | ft8 | ft10 | average |
|---|---|---|---|
| DEV phone, mean over 90 / 95 / 97 / 98% recall (the rule) | 8.3 | 13.8 | **7.3** |
| TEST phone4, the same mean | 8.2 | 8.0 | **5.0** [-5.0, -1.1]* |
| TEST phone4 at 97% recall | 10.8 | 10.3 | **5.9** [-7.1, -0.7]* |
| - no person / modest women / men | 5.6 / 25.8 / 8.3 | 8.1 / 16.5 / 9.7 | 2.5* / 14.8* / 6.9 |
| TEST feed at the same threshold: no person / modest women | 3.5 / 15.0 | 2.4 / 13.1 | 1.0 / 4.7 |
| Nude head, false covers, mean over 98 / 99 / 99.5% recall: DEV / TEST | 8.2 / 28.8 | 7.0 / 26.7 | 5.4* / 16.6 |
| Level 3 on TEST phone4, modest women covered at 95% recall | 42.6 | 24.6* | 27.3* |

- **ft10 alone fails the rule.** It is better exactly where its labels are (modest women) and worse on objects and men: 84% of its new rows were women.
- **The average passes all of it.** It was a second look with one hypothesis, after ft10 alone had failed. The two teachers make partly different errors (r = 0.69 on modest women).
  Teachers never run on the phone, so averaging them is free there. (Averaging students on the phone was another question, tried without gain.)
- **Level 3:** ft8 learned that sleeves count. At 95% level-3 recall it covers 75% of the 52 women with only a short sleeve, ft10 35%, the plain average 58%. So f24's average weighs
  ft10 double for `t_casual` and `t_reveal`.
- Teacher numbers only: how much passes to the phone model is what f24 measures. The gap to the teacher was 9 points for f19 (19.6 against 10.8 at 97%).

Labels, final count of the night: 6,153 new rows (3,366 Gemini, 2,787 Haiku; 1,460 without a woman, against 691 in ft10's pack). Hidden controls over all Haiku parts:
exposed found 114 of 122, not exposed kept 50 of 54. Teacher ft11 (SigLIP 2 base) trains on all of them as a third voice for the average.

## f24: the averaged teacher (24 Dec 2026): a small, significant gain, but only a fifth of the way to the teacher
f19's exact recipe, teacher = average of ft8 and ft10, warm start from f19_ema, 79 min on T4. f24p = f24 + two short epochs with 60% real phone regions (6 min).
Locked v6, app rule, thresholds from dev (`compare_students.py f24 --ref f19 --also f24p`):

| model | L1 / L2 recall, test | false covers, test | dev | phone modest women | phone no person | phone men |
|---|---|---|---|---|---|---|
| f19 (in the app) | 98.2 / 92.3 | 13.9% | 13.8% | 18.7% | 2.7% | 21.5% |
| f24 | 98.2 / 91.9 | **12.5% [-2.2, -0.5]*** | 12.2%* | 16.1% | 2.4% | 22.7% |
| f24p | 98.2 / 91.9 | **12.2% [-2.6, -0.7]*** | 11.7%* | 14.3% | 2.6% | 22.1% |
| ft8 (teacher) | 96.6 / 91.3 | 7.6% | 7.1% | 9.8% | 1.8% | 4.3% |

- At the paid launch's 97% L2 recall the strong head gives 19.6 (f19), 16.4 (f24), 17.0 (f24p), all inside the noise; 98-99.5% nudity recall is as far as before (~50% covers).
- **The user's 41 reports did not move:** at 92% recall f19 covers 20 of them, f24 21, f24p 21, the averaged teacher 8. (The reports were picked by f17-f19's own errors, and f24 starts
  from f19, so they are the hardest test for it.) What the teacher knows about such images does not reach the student: the gap is the student's generalization, not the teacher.
- f24p against f24: fewer modest women, nothing else, not significant. Keep the idea (more weight on real phone regions), not the model.

## What is in the images the two teachers hesitate on? (24 Dec 2026, 1,091 phone regions, Haiku, parts H62-H83)
Picked from all of `phone_train` (nothing private, not labeled before): the average of ft8 and ft10 is at 0.05-0.90 for strong, or it is below 0.05 but the two differ by
more than 2 logits. 979 usable answers; hidden controls: exposed found 37 of 44, not exposed kept 20 of 20.

| group | images | exposed | no woman at all | exposed among those |
|---|---|---|---|---|
| average 0.05-0.42 | 378 | 15 (4%) | 305 | 0 |
| average 0.42-0.90 (covered) | 83 | 24 (29%) | 19 | 0 |
| average < 0.05, the teachers disagree | 518 | 2 | 477 | 0 |

- **Hesitation is almost always a false cover**, and on images without a woman always: 0 of 801 exposed.
- Where only one teacher covers (> 0.42), it is wrong 9 times in 10 (ft8 right in 4 of 53, ft10 in 14 of 101). AUC of "exposed" here: ft8 0.790, ft10 0.832, average 0.889.
- Of 214 images marked `unreadable`, 73 show no trace of a person (black video frames, strips of UI). They now train as "nothing exposed": the app must not cover what it
  cannot recognize. Pack for the next teachers: 8,038 rows (4,218 Gemini, 3,820 Haiku), 2,482 of them without a woman (ft10 had 691).
- 358 regions may show a minor by their label. The teachers never trained on them; the students f19-f24 did (soft labels). From the next run on they are out (`drop`).

## How far are the models from the paid-launch targets of spec 2.3.4? (24 Dec 2026, `ml/calibrate_paid.py`, locked v6)
The app's rule with both thresholds set for the targets (L1 recall 99.5%, L2 strong recall 97% on phone regions). Thresholds picked on four folds, reported on the fifth.

| model | L1 recall / covers of what is not nude (target 99.5 / 25) | L2 strong recall / annoying covers, phone (target 97 / 20) | no person / modest woman / man |
|---|---|---|---|
| f19 (in the app) | 98.2 / 48.4 | 97.0 / **30.0** | 10.2 / 65.6 / 93.9 |
| ft8 | 99.6 / 30.3 | 96.3 / 17.7 | 10.3 / 24.6 / 63.2 |
| average ft8 + ft10 | 99.4 / 21.8 | 96.7 / **13.3** | 4.4 / 21.0 / 69.3 |

- **The averaged teacher is at the targets within noise; the phone model is not.** So the targets are reachable with these labels, and the work is on the student.
- **The nudity target is what hurts f19 at level 2 too:** 99.5% needs a nude threshold of ~0, which covers every man and most modest women (level 2 alone, strong head: 19.6%).
  Nude head alone, covers at 98 / 99 / 99.5% recall: f19 26.5 / 44.6 / 80.7%, ft8 9.5 / 19.4 / 22.5%, average 5.9 / 17.4 / 22.8%.
- **The last percent is mostly thongs.** In 10 of the 713 nude rows all three models say < 0.05, and in 9 of the 10 they are sure of level 2: thong bikinis from behind, nudity by the
  guide (v5) but not by what the models learned. They are covered at level 2 anyway. 99.5% cannot be proven before those labels are checked.
- At 97% recall the app's gate `woman >= 0.40` hurts (f19 on TEST: 29.1% annoying with it, 19.6% without): the paid operating point needs a lower gate.

## Batch-norm statistics re-estimated on real phone regions (24 Dec 2026, f19, PC): rejected
Idea: only ~7% of the student's training images are phone regions, so its stored batch-norm statistics might fit web photos better. They were re-estimated on 1,500
regions of `phone_train` and mixed in (0 = as shipped, 1 = phone only). Strong head, annoying covers, mean over 90 / 95 / 97 / 98% L2-strong recall:

| share of phone statistics | 0 | 0.25 | 0.5 | 1 |
|---|---|---|---|---|
| DEV phone | 13.2 | 13.2 | 14.0 | 19.7* |
| TEST phone4 | 15.5 | 16.7 | 18.7 | 23.2* |

The stored statistics already fit phone regions (median shift of the means 0.012 std, variance ratio 0.99), so there is nothing to correct. Don't repeat.

## More teachers in the average: ft11 and ft12 (24 Dec 2026, locked v6)
ft11 = SigLIP 2 backbone, ft10's labels. ft12 = SigLIP with all 8,038 new phone labels (incl. the 1,091 images the first two teachers disagreed on). Alone each is at the level of
ft8 / ft10. In the average (mean of the logits; level 3: ft8 has half the weight):

| average of | annoying covers on phone regions, mean over 90-98% recall, DEV / TEST | nude head, covers at 98-99.5% recall, TEST | level 3, DEV / TEST | paid targets: L1 recall / covers, L2 recall / annoying |
|---|---|---|---|---|
| ft8 | 8.3 / 8.2 | 29.8 | 26.8 / 41.8 | 99.6 / 30.3, 96.3 / 17.7 |
| ft8, ft10 | 7.3 / 5.0 | 17.5 | 25.3 / 25.8 | 99.4 / 21.8, 96.7 / 13.3 |
| ft8, ft10, ft11 | 5.1 / 4.9 | 11.9* | 21.6 / 25.0 | 99.6 / 20.3, 96.3 / 12.4 |
| ft8, ft10, ft11, ft12 | 4.9 / 4.7 | 11.5 | 20.9 / 24.6 | 99.6 / 18.2, 96.4 / 10.9 |

- Every teacher helps a little and never hurts; the second gave the most (`*` = significant against the row above). The teachers are no longer the limit: the phone model covers 2-3 times as much.
- On the user's 41 false-cover reports, at 92 / 95 / 97% recall: average of two 8 / 11 / 12, of three 8 / 10 / 11, f19 20 / 29 / 30.

## Image mixing in a short training: no gain (f26, 24 Dec 2026)
f26 = f24 + half of the samples are blends of two images, scored by the teachers on the same blend (8 epochs of 60k, the last one clean); f26p = with the phone stage of f24p.
- App rule, thresholds from dev: test false covers f24 12.5%, f26 14.1%*, f26p 14.0%* at the same recall. Equal L2 recall 90 / 95 / 97 / 98%: f24 5.0 / 12.0 / 16.4 / 26.4, f26 5.8 / 11.9 / 19.8 / 22.7.
- The user's reports: f24 21 / 28 / 31, f26 24 / 28 / 32, f26p 21 / 26 / 33.
- So blending does not help 480k views. Whether it helps a training 50 times longer is open (f27).

**New measure: `ml/teacher_distance.py`**, the distance from the teachers' average on locked images the student never saw (KL, 1/1000 nat). Every image counts, not only those near a
threshold, so it separates two trainings that recall / false covers cannot (interval about ±3). Phone regions, 3,389 images:

| | f19 | f24 | f26 | f24p | f26p | another teacher (ft12) |
|---|---|---|---|---|---|---|
| all phone regions | 109.0* | 83.0 | 83.0 | 77.3* | 77.5* | 36.5* |
| ordinary dressed women | 162.7* | 122.1 | 119.3 | 94.3* | 92.4* | 46.7* |

- **More weight on real phone regions (the phone stage: 60% of the samples, 7% before) is what brings the student closer to the teachers on new phone images.** Blending changes nothing.
- There is a long way to go: another teacher is at 36.5, the best student at 77.

**Where the student covers and the teachers do not** (95% recall, all locked phone regions): 118 of 552 ordinary dressed women, 68 of 1,512 without a person, 11 of 163 men; the other way round 13, 15 and 3.
Mostly outfits on TikTok and Google Images, crowded beaches, drawings, men in swimwear, evening and wedding dresses. That is what `ml/kaggle_oi_fetch5` (225k Open Images photos, no human labels) adds.

## A fifth teacher, ft13 (24 Dec 2026)
ft13 = SigLIP 2 on the same labels as ft12. Average of five against four (locked v6): annoying covers on phone regions, mean over 90-98% recall, DEV 4.9 -> 3.8, TEST 4.7 -> 4.3;
nude head TEST 11.5 -> 9.9. Leaving one out of the five: without ft8 clearly worse (DEV +1.9*, TEST +1.1*), without any other +0.1 to +1.8. **The teacher is now ft8 (1:1) + ft10 + ft11 + ft12 + ft13 (1:2).**

## Locked v7: the test's own labels were the limit at 97-99.5% recall (24 Dec 2026)
A target of 99.5% allows 3 misses in 700, so a few wrong labels decide the threshold. Blind second look by Haiku (with controls), the disputed images decided from contact sheets:

| looked at | result |
|---|---|
| 119 nude positives that a model doubts | 45 thong-type garments, 36 real nudity, 17 implied, 16 no nudity at all, 5 undecidable |
| 60 nude positives, control | 57 real or implied, 2 thong-type, 1 undecidable |
| 82 not-nude images scored high | 77 right, 1 small real nudity, 4 dropped |
| 79 exposed phone regions that the five teachers doubt | 44 right, 25 wrong (15 shoulders only, 5 level 3 only, 3 modest, 2 no person: a dog in a flowery harness, a beach from far away), 9 borderline, 1 dropped |
| 161 modest / no person / man that the teachers cover | 152 right, 4 exposed (two women in sports bras labeled "man"), 5 shoulders only |

Controls of level 2: 18 of 20 exposed and 19 of 20 modest confirmed. v7 = v6 with these fixes, `nude_kind` on the checked nude rows, 39 images that may show a minor out. Only disputed rows were
checked, so v7 is kinder to every model than v6: compare models on it, not v7 with v6. On v7: f24 against f19 at equal recall, test false covers 14.1 -> **11.5% [-3.4, -1.8]***; f24p 11.8%*, f26 14.3%.

## The paid targets again, with a nudity threshold of its own for level 2 (24 Dec 2026, `ml/calibrate_paid.py`, locked v7, 5 folds)
Until now one nudity threshold served all levels. 99.5% nudity recall needs a very low one, and level 2 paid for it. But at level 2 the exposure output catches nudity too, so its
nudity threshold can be higher **without missing any**: nudity is still covered 99.6-99.9% at level 2. (Guide as it is today; annoying covers on phone regions; target 97 / 20.)

| | level 2, one threshold | level 2, its own threshold | of them: no person / modest woman / man |
|---|---|---|---|
| f19 (in the app) | 96.6 / 44.8 | 96.8 / 23.9 | 11.5 / 50.3 / 50.6 |
| **f24** | 96.8 / 54.2 | **96.9 / 18.1** | 8.7 / 36.7 / 43.8 |
| f24p | 96.6 / 31.5 | 97.2 / 19.0 | 9.3 / 40.7 / 35.8 |
| average of five teachers | 96.2 / 9.3 | 96.6 / 4.2 | 1.7 / 10.6 / 6.8 |

- **The level-2 target is reached by f24 with thresholds alone** (inside the noise of 97%). A third threshold, for pictures without a woman, helps men only and costs level-1 recall (99.1%): not worth it for f24.
- Ship (all rows): f24 level 2 nude 0.024, strong 0.111, woman gate 0.4; level 1 nude 0.002.

**Level 1 is a question of definition.** The guide calls a thong nudity ("more than half of one buttock cheek bare"); the models see swimwear, and a third of the doubted positives are such garments.
If they were level 2 (still covered there and at level 3), at 99.5% nudity recall:

| covers of what is not nude (target 25%) | guide as is | thong-type garments at level 2 |
|---|---|---|
| f19 | 56.4 | 45.0 |
| f24 | 61.3 | 36.6 |
| f24p | 41.6 | **29.8** |
| average of five teachers | 19.1 | **5.6** |

- With that change the teacher is far below the target and the best small model is close to it. **Not decided (user).** `--strings2` computes it.
- Clear nudity that the phone models still miss: sheer or open lingerie, close-ups of genitals, educational strips, black-and-white photos, topless women in street scenes, tiny thumbnails.

## f29: the phone model reaches the paid targets inside the noise (24 Dec 2026)
Two short trainings side by side on the two T4s, both from f24, 78 minutes, ~0.3M views each, three teachers (ft8 + ft10 + ft11) scoring **every** view online, 30% of the views real phone regions,
396k rows (228k of f24 + 168k more Open Images photos without any label of their own). The only difference: `feat` must also predict the teachers' pooled representation (`--feat 10`,
768 numbers per teacher, through a linear layer that is thrown away). It made 17% more steps in the same time (2,786 / 2,380), so part of its lead may be that.

| distance from the teachers on unseen images (KL x1000) | f24 | f24p | f29 (base) | **f29f (feat)** |
|---|---|---|---|---|
| phone regions (3,380) | 82.0 | 76.5 | 68.9 | **64.2** [-8.1, -0.8]* against f29 |
| of them modest women | 122.3 | 93.4 | 99.3 | 90.2* |
| web photos (2,430) | 88.9 | 89.4 | 86.5 | **79.0*** |

Paid targets, locked v7, 5 folds (recall / needless covers), the guide as it is today:

| | target | f24 | f24p | f29 | **f29f** | five teachers |
|---|---|---|---|---|---|---|
| level 2, its own nudity threshold | 97 / 20 | 96.9 / 18.1 | 97.2 / 19.0 | 96.6 / 17.1 | **96.9 / 16.3** (no person 7.8, modest 34.5, man 34.6) | 96.6 / 4.2 |
| level 1, one nudity threshold | 99.5 / 25 | 99.6 / 61.3 | 99.6 / 41.6 | 99.7 / 33.6 | **99.7 / 27.4** | 99.6 / 19.1 |
| level 1, another threshold when no woman is seen | 99.5 / 25 | 99.1 / 41.3 | 99.3 / 33.3 | 99.4 / 25.4 | **99.4 / 20.3** | |

- Thresholds chosen on dev alone, checked on test: f29f level 1 99.7 / 18.8 (two nudity thresholds), level 2 97.9 / 20.3. **So f29f is at both targets inside the noise, without changing any definition.**
- At f24's recall its false covers on the test are 12.7 -> 11.3%*; modest women on phone regions 15.4 -> 12.3%, men 22.2 -> 11.1%.
- The user's 41 reports at 95% recall: f19 29, f24 27, f29 26, **f29f 26**, average of three teachers 8. These are the hardest cases by construction (all of them fooled the shipped model); 18 of the 26 are modest women.
- What the change says: every step toward "patient" distillation (every view scored online, more varied photos, more phone regions, the teachers' representation) helped, after months in which
  recipes, packs and sizes did not. The run was tiny; the long one (f27 / f28) has 20-200 times more views.
- **Averaging the weights of the phone models does not work:** f29 + f29f, batch-norm statistics measured again: distance 73.3, worse than either (68.9, 64.2). Do not repeat.

## f29f in the app: 0.5.0-beta7 (24 Dec 2026, `ml/calibrate_app.py`, locked v7)
Level 1 = nudity caught / covers of what is not nude, all rows; levels 2 and 3 = exposed content caught / needless covers, phone regions only (level 2: no person, modest woman, man).

| | level 1 | level 2 | needless at level 2 by kind | nudity at level 2 | level 3 | the user's 41 reports still covered |
|---|---|---|---|---|---|---|
| f19 as shipped (beta6) | 94.8 / 6.9 | 91.0 / 7.8 | 2.7 / 18.2 / 21.0 | 98.8 | 81.6 / 11.2 | 20 |
| **f29f balanced (default)** | 98.1 / 11.1 | 91.2 / 5.6 | 2.1 / 14.3 / 9.3 | 99.1 | 85.6 / 10.3 | 17 |
| f29f strict (paid targets) | 99.6 / 20.3 | 97.1 / 16.6 | 8.1 / 41.8 / 11.1 | 99.6 | 93.0 / 21.6 | ~31 |
| f29f relaxed | 96.1 / 7.4 | 87.1 / 2.9 | 1.1 / 7.0 / 5.6 | 98.2 | 80.6 / 6.9 | |

**Corrected on 24 Dec, 11:45.** The calibration compared the stored size of a crop with the phone's 302 px, but the crops come from half-size screens: regions of up to 604 px got the
small regions' threshold (0.6), and the table said 88.8 / 6.6 for f19 and 89.1 / 4.7 for f29f. In truth both catch ~91% at level 2, and beta7 covers 5.6% for nothing instead of 7.8%.
With the right unit 89% recall would need `t_strong` .396: 4.6% needless, 14 of the 48 reports instead of 19, 61 covers in real use instead of 69 (3 of the 8 are right ones). Not shipped: the next model gets it right.

- **"At both paid targets" is true of the strict setting only.** The default catches as much as beta6 and covers less for nothing; the targets' 97% recall costs 3 times the needless covers.
  The shipped thresholds were chosen on all rows; the 5-fold estimate of balanced level 2 is 90.9 / 5.9.
- One nudity threshold per level: at level 1 it is the only thing that catches nudity (0.024), at levels 2-3 `strong` does too, so 0.05 loses nothing. Another one when no woman is seen (0.05 / 0.15).
- `t_nude_sure` 0.9 holds: 73% of the nudity and 0.08% of the rest. A separate threshold for small regions does not help on the locked test, but it uncovers some of the user's reports (kept).
- **On the phone (Redmi 13, GPU):** 18-22 ms per region as f19, 6-9 new regions of an image search in 110-200 ms. Chrome, level 2 balanced: image searches of living rooms, road maps, plates of food and
  women in business suits, and Wikipedia's "Beach" (empty beaches): **no cover at all**; Wikipedia's "Swimsuit" and a search for bikinis: every photo covered (7 pages, not a statistic).

## Teachers averaged by their weights (24 Dec 2026, partial: 5,364 of 5,810 rows of locked v7, soup1 only)
ft8 + ft10 + ft12 share their starting weights, so the average of their WEIGHTS is one network with the cost of one. Level 2, phone regions, needless covers, mean over 90-98% recall: 3.1, the
average of the three outputs 3.3, all five 2.9. **Nudity is weaker:** covers at 98 / 99 / 99.5% recall 2.7 / 6.8 / 17.0 against 1.2 / 2.5 / 12.0 for the three outputs and .9 / 1.4 / 6.1 for all five.
Open: the second one (ft11 + ft13), and whether the long training should use two merged networks (2.5 times more views in the same time) or three separate ones.

## Public photos inside an imitated phone screen (`ml/phone_look.py`, branch `fast-data`, 24 Dec 2026)
How well f24's features tell a real phone region from a training view (AUC; 0.5 = cannot): the bare photo .977, the old grey frames .958, the new imitation .864. ~12 ms per view. Whether it helps the
phone model is not tested yet.

## Where the phone model still covers for nothing: reports, real use, sharpness (24 Dec 2026, PC only)
**The user's reports** (63, 48 of them with an image; 9 new ones). Balanced thresholds of the app: f19 covers 23 of the 48, **f29f 19, the five teachers 8** (5 of them in common). In 14 of f29f's 19 the
teachers are right, so these are the phone model's own errors: dressed women (mirror, bride, white shirt before the sea, long skirt, striped shirt, red-carpet dress), men in a tank top and
running, a cartoon woman, a page of shoes, a chat screenshot, a row of stories; and 3 tiny round pictures that the teachers cover too.

**Real use: 834 regions of 118 full-size screens** (routine captures of the user's own phone, scored on this PC, nobody looked at them), the app's rule:

| region's long side on the phone | regions | f29f covers | the teachers | both | f29f alone | the teachers alone |
|---|---|---|---|---|---|---|
| up to 302 px | 558 (67%) | 8 | 2 | 2 | 6 | 0 |
| 302-640 | 119 | 22 | 18 | 18 | 4 | 0 |
| more than 640 | 157 | 39 | 34 | 32 | 7 | 2 |
| all | 834 | **69 (8.3%)** | **54 (6.5%)** | 52 | **17** | 2 |

- So a quarter of what the app covers in real use is the phone model's own mistake (17 of 69), and it misses almost nothing that the teachers cover. All its scores are too high there:
  +.4 to +1.0 log-odds over the teachers' (strong +1.0 on small regions).
- **Two thirds of the regions in real use are small, most of them ~190 px, and the training never showed them as the phone sees them.** All our phone images (training and locked test) were cut from screens
  recorded at half size with JPEG 85. The same region given to f29f as the phone cuts it, against cut from the half-size screen: small regions 8 against 2 covers (strong +.35 log-odds), larger ones the same.
  **The locked test therefore understates the needless covers on small regions.** Bilinear shrinking on the phone against antialiased on the PC makes no difference (.08 log-odds).
- Phone against PC for the same region and model (f18, 1,761 regions): the phone's scores are .2-.4 log-odds higher under 900 px, the same effect.
- `ml/phone_look.py` now draws small regions sharp (65%) or half-size (35%), round pictures and lists included, in 30% of the imitated screens.
- Next to a checkpoint's locked numbers, report the 48 reports and these 834 regions (`ml/real_use.py`).

## Short trials before the long training (24 Dec 2026, `ml/train_long.py`, Modal A100-40GB, 700 steps = .36M views and 74k scored views each, from f29f)
Exam on the GPU, teachers as judges, photos that no trial trained on: distance from the teachers (KL, 1/1000 nat) / needless covers at 93-99% strong recall / at 96-99.5% nudity recall. f29f had seen the phone
regions in its own training and the public photos about once, so its phone numbers flatter it.

| | what is different | real phone regions (1,671) | public photos (6,000) | the same photos in imitated phone screens | real use (834 regions): distance small / larger, needless covers |
|---|---|---|---|---|---|
| f29f | the start | 51.5 / 4.0 | 62.6 / 10.6 / 7.8 | 66.5 / 14.5 | 26.6 / 45.7, 17 of 69 |
| t_base | the new trainer | 65.6 / 8.8 | 66.8 / 12.5 / 8.9 | 55.8 / 17.7 | 21.3 / 35.9, 12 of 61 |
| t_center | loss centred on the app's thresholds | 62.8 / 9.5 | 69.7 / 15.7 / 20.2 | 56.6 / 18.7 | |
| t_prio | views with a large loss drawn more often | 60.8 / 9.1 | 70.1 / 11.8 / 13.0 | 57.0 / 16.8 | |
| t_quiet | half the colour jitter, no dropout | 66.8 / 9.8 | 70.2 / 13.9 / 10.9 | 56.1 / 16.6 | |
| t_feat | the features' weight falls to 10% | 63.1 / 7.5 | 69.3 / 13.6 / 15.3 | 56.0 / 12.3 | |
| t2_new | the teachers see the student's damaged picture; 35% exposed + 20% unsure views in a batch; nudity and strong x3 where the teachers say yes; stretched like the app | 67.2 / 9.2 | 71.8 / 12.6 / 4.8 | 54.2 / 11.0 | 21.1 / 41.3, 15 of 67 |
| t2_patch | t2_new + the teachers' patch tokens (7 x 7) | 67.8 / 9.1 | 70.6 / 11.9 / 9.0 | 52.4 / 13.2 | 23.2 / 42.1, 15 of 65 |

- 700 steps heat the model up and do not cool it below f29f on public photos: the differences between recipes are small against that, and the needless covers swing by +-3 points between like recipes.
- What repeats: imitated phone screens get closer in every trial (the new `phone_look.py`), and the teachers' view = the student's view helps exactly there. Centring the loss and drawing by loss do not help nudity.
- **Speed: 235-250 ms per step of 512 views, a view used 5 times = 2,050-2,180 views a second, $3.02 an hour.**

## f30a: the long training (24 Dec 2026, `ml/train_long.py`, Modal A100-40GB, 92 minutes, from f29f)
24,425 steps = 12.5M views, 2.5M of them fresh, one cosine down to 0; 388,771 rows (no new photos); recipe of t2_patch (the teachers see the student's damaged picture, 25% exposed + 20% unsure
views, stretched like the app, patch tokens, the features' weight falls to 30%). f30a cost $4.2, with the seven trials $7.0 of the $8 that the user allowed. The month stands at $28.11 of the free $30.

| teachers as judges, KL (1/1000 nat) / needless % at 93-99% strong recall / at 96-99.5% nudity recall | real phone regions (1,671) | public photos (6,000) | the same in imitated phone screens |
|---|---|---|---|
| f29f (had seen the phone regions) | 51.5 / 4.0 | 62.6 / 10.6 / 7.8 | 66.5 / 14.5 |
| **f30a** | 47.8 / 4.5 | **39.6 / 5.4 / 2.5** | **30.6 / 6.5** |

| real use (834 regions of the user's phone, thresholds of beta7) | covers | of the teachers' 54 | needless | the 50 false-cover reports still covered (needless) | distance small / larger |
|---|---|---|---|---|---|
| f29f | 69 | 52 | 17 | 19 (14) | 26.6 / 45.7 |
| step 2,714 / 5,428 / 8,142 / 16,283, statistics measured again | 65 / 66 / 61 / 59 | 51 / 50 / 51 / 51 | 14 / 16 / 10 / 8 | 14 / 14 / 14 / 12 | 9.3 / 48.2, 16.1 / 41.6, 14.0 / 34.6, 12.5 / 29.1 |
| **f30a** | 50 | 48 | **2** | **11 (5)** | 11.5 / 39.8 |
| **f30a at its own balanced thresholds** (calibrated on locked v7, below) | 51 | 49 | **2** | **11 (5)** | |
| f30a, thresholds .6 lower (logits) = as many of the teachers' covers as f29f | 58 | 52 | 6 | 17 (11) | |

**Locked v7** (`ml/out/f30/*_f30a.log`):

| | f29f | f30a |
|---|---|---|
| real phone regions (test part), strong head: needless covers at 90 / 95 / 97 / 98% recall | 3.1 / 9.9 / 13.8 / 16.9 | **2.1 / 3.7 / 6.2 / 9.3** (the last three significant; ft8 alone 2.9 / 5.4 / 9.5 / 12.7) |
| app, strict, level 2: nudity / level-2 recall / needless on phone regions (target 97 / 20) | 99.6 / 97.1 / 16.6 | 99.6 / 97.1 / **7.0** |
| app, strict, level 1: nudity recall / covers of what is not nude (target 99.5 / 25) | 99.6 / 20.3 | 99.6 / 19.2 |
| app, balanced, level 2: level-2 recall (small regions) / needless on phone regions | 91.2 / 5.6 | 91.0 (81.8) / **3.3** (no person 1.0, modest women 8.1, men 8.6) |

The app rows are `ml/calibrate_app.py f30a --compare f29f`: thresholds chosen on the rows they are reported on, for both models alike. Closer to the teachers in every group of phone regions
(modest women 94.8 -> 74.4, men 46.7 -> 19.3, no person 41.1 -> 31.5, exposed 64.5 -> 52.3) and on web photos (76.5 -> 64.1), all significant.

- **At its own thresholds f30a keeps these gains.** What it misses of the teachers' 54: five borderline regions (teachers .36-.81), against two of f29f. The 11 reports that stay: six where the teachers
  are above .37 themselves (avatars of women in short dresses, an arm close-up, two women in trousers) and five that are the phone model's own: a modest woman in beige, two women in long dresses
  behind leaves, a woman at a mirror, a male runner, a grid of sandals.
- **A mid-run exam lies while the learning rate is high:** the averaged weights were paired with the batch-norm statistics of the running weights (KL 139-182 at steps 2,714-8,142; f29f 51). Measuring
  the statistics again (`settle()` in the trainer) removes it.
- **The training gap lies too:** it fell to .055 and rose to .073 while the learning rate went to 0, yet the held-out exam was best at the very end. A view is used up to 5 times within ~400 steps, and
  a high learning rate remembers it for that long. Judge by the held-out exam.
- **More different pictures come first.** The same exam on 400 + 400 pictures that are trained on and as many that are not (step 5,428, free CPU jobs): phone 61.2 -> 37.1 on trained ones, 47.8 -> 67.6 on
  held-out ones; public 55.2 -> 46.0 against 59.9 -> 60.8. To be repeated with the final weights and 1,500 pictures.
- Filling the letterbox's black part with repeated or mirrored copies at test time makes it worse (distance 66 -> 79 / 86).
- **All numbers above that were measured on the PC (real use, reports, locked v7) are of f30a with a fault in how it sees black. Use f30b, below.**

### f30b = f30a with the right black (24 Dec 2026, `ml/fix_black.py`; no training)
**The fault.** f30a scored wide photos (w/h > 1.4) 1-2.5 logits lower than the teachers, exposed or not, on every app and even on its own training views; at its balanced thresholds it caught 82% of
the exposed 16:9 pictures against 93% of f29f. Cause: the run trained (and examined itself) in bfloat16. Its normalized black, -2.1183 / -2.0360 / -1.8047, is rounded there to -2.125 / -2.03125 /
-1.8047, and the letterbox's padding is always exactly that colour, so the net learned this very value. In float32 (this PC, the phone) black is .005 away, and one early channel falls off a cliff.
Found by running the same weights both ways (300 clean photos, distance from two teachers):

| | all | w/h < .8 | .8-1.4 | 1.4-1.6 | > 1.6 |
|---|---|---|---|---|---|
| f29f, float32 or bfloat16 | 48.4 | 48.1 | 46.1 | 51.5 | 39.1 |
| f30a, float32 (as measured until now) | 61.5 | 34.6 | 41.5 | 88.7 | 58.0 |
| f30a, everything in bfloat16 (as trained) | 37.6 | 35.9 | 33.5 | 42.2 | 31.8 |
| f30a, float32, only the input of the first layer rounded | 40.1 | 34.3 | 33.5 | 48.4 | 33.4 |
| **f30b**: black at its rounded value - .03 | **36.5** | | | | |

From -.006 to -.1 below the rounded value the distance is flat (36.5-38.2); .004 above it is 59.4. So black goes to the middle of the flat range, through the `mean` and `std` buffers of the weights file:
nothing changes in the app. f29f does not depend on black at all (48.0-48.5 from -.05 to +.05; trained in float16 on a T4).

| at each model's own balanced thresholds | f29f (beta7) | f30a | **f30b** |
|---|---|---|---|
| distance from the five teachers, phone regions of locked v7 / larger regions of real use | 65.0 / 45.7 | 55.7 / 39.8 | **38.1 / 24.2** |
| exposed pictures caught, all / 16:9 / wider than 1.9 (locked v7) | 95.0 / 92.6 / 85.3 | 94.2 / 81.9 / 84.2 | 94.9 / 90.4 / 88.4 |
| needless covers on phone regions of locked v7 | 6.5 | 3.6 | **3.5** |
| strict, level 2 (target 97 / 20): recall / needless | 97.1 / 16.6 | 97.1 / 7.0 | 97.2 / 8.2 |
| strict, level 1 (target 99.5 / 25): recall / covers of what is not nude | 99.6 / 20.3 | 99.6 / 19.2 | 99.6 / 17.4 |
| real use: covers of the teachers' 54 / needless | 52 / 17 | 49 / 2 | **50 / 4** |
| the 50 false-cover reports: still covered / of these not by the teachers | 19 / 14 | 11 / 5 | **10 / 4** |

- **With the teachers as judges** (4,519 phone regions of locked v7, level 2, balanced): f30b covers 123 that they leave alone, f29f 312; both miss 95 of theirs. The 123: bare shoulders (level 3 only) 43,
  modest women 25, no person 16, men 13, level-3-only 12, the rest exposed or borderline; f29f had 116 / 75 / 55 / 16 / 28. Small regions (<= 302 px): 0.
- The model file for the phone is `ml/out/f30/f30b_320.tflite` (largest difference from torch .0035; in float16 arithmetic no score moves by more than .003).
- At equal recall over all shapes f30b and f30a are the same (strong head, needless at 90 / 95 / 97 / 98%: 2.4 / 4.3 / 7.0 / 8.1 against 2.1 / 3.9 / 6.6 / 10.5): the repair makes it fair to wide photos.
- **Squeezing wide photos** (long side at most L times the short one, so that they fill more of the input) looked like the remedy while the cause was unknown (f30a 55.7 -> 41.7 at L = 1.25). With f30b it
  gives nothing without training: 38.5 / 39.6 / 43.1 at L = 1.55 / 1.35 / 1.15.
- **For every later run:** `train_long.py --black .05` moves each view's colours a little, so that no exact value is learned, and the exam and the batch-norm statistics are computed in float32.
  The mid-run exam of f30a on Kaggle's CPU (above) had this fault too, for trained and held-out pictures alike.

## f30b in the app: 0.5.0-beta8 (24 Dec 2026, `ml/calibrate_app.py f30b`, locked v7)
Read like the table of beta7: level 1 = nudity caught / covers of what is not nude, all rows; levels 2 and 3 = exposed content caught / needless covers, phone regions only.

| | level 1 | level 2 | needless at level 2: no person / modest women / men | nudity at level 2 | level 3 | the 50 reports still covered |
|---|---|---|---|---|---|---|
| f29f balanced (beta7) | 98.1 / 11.1 | 91.2 / 5.6 | 2.1 / 14.3 / 9.3 | 99.1 | 85.6 / 10.3 | 19 |
| **f30b balanced (default)** | 98.1 / 8.5 | 91.0 / **3.0** | .9 / 7.5 / 6.8 | 99.4 | 85.1 / 8.0 | **10** |
| f29f strict | 99.6 / 20.3 | 97.1 / 16.6 | 8.1 / 41.8 / 11.1 | 99.6 | 93.0 / 21.6 | |
| **f30b strict (paid targets)** | 99.6 / 17.4 | 97.2 / **8.2** | 3.2 / 22.2 / 7.4 | 99.6 | 93.3 / 15.6 | |
| f30b relaxed | 96.6 / 3.6 | 86.0 / 1.8 | .3 / 5.3 / 3.1 | 98.7 | 80.6 / 5.4 | |

- The second look before a borderline cover (`CoverHold.kt`, measured with f29f) keeps its margin of 2: 87% of the right covers at level 2 and 87% at level 3 pass it and show at once (f29f 86 / 86%).

## The teachers' own errors (24 Dec 2026, five teachers against the labels of locked v7, phone regions, level 2, balanced)
| covered, of | teachers | f30b |
|---|---|---|
| no person, 2,060 | 12 | 23 |
| men, 197 | 21 | 30 |
| modest women, 726 | 38 | 52 |
| bare shoulders (level 3), 388 | 115 | 138 |
| the rest of level 3, 121 | 32 | 29 |
| exposed, 872 | 823 (94.4%) | 797 (91.4%) |
| nude, 138 | 138 | 136 |

- Needless covers without the level-3 groups, of 2,983 regions: teachers 71, f30b 105. **51 are shared, 54 are the phone model's own**: half of what is left can only be fixed in the teachers.
- What the 71 are (looked at, sheet of 71): ~25 men in swimwear, shirtless, bodybuilders, men's legs; ~18 crowded beaches, pools and people too small to count (the guide's size bar); ~8 partial crops, for
  example only the head in a swimwear ad; 8-10 are errors of the test's labels.
- Why: of the ~74,000 rows the teachers learned from, about 1,350 are bare-chested men without a woman labeled "not strong". So the next teachers get more men and more crowded beaches.

## f30b on pictures it never saw (24 Dec 2026, Kaggle CPU, float32, 1,500 pictures each)
Distance from the five teachers (100 x mean KL), f29f -> f30b, paired, 95% interval. The held-out rows were kept out of the long training (`held_from`, `held_public`), the trained rows are of the same sources.

| | held-out | trained |
|---|---|---|
| public photos | 62.1 -> 40.6, **-21.5 +- 4.6** | 61.7 -> 34.5, **-27.3 +- 4.7** |
| the same as imitated phone screens | 67.2 -> 30.8, -36.3 +- 6.3 | 63.1 -> 28.1, -35.1 +- 6.0 |

- **79% of the gain on trained photos also shows on photos it never saw**, on imitated screens all of it. The rule set before the run: >= .8 = more steps first, <= .6 = more photos first. So more steps and more photos
  both still pay: f31 gets both. (The mid-run exam that said "photos first" was half precision against float32, the fault above.)

## 0.5.0-beta8 on the phone (24 Dec 2026, Redmi 13, Chrome, balanced)
| page, two scrolls | regions classified | covers | ms a region |
|---|---|---|---|
| Wikipedia, Beach | 8 | 0 | 22 |
| Wikipedia, Swimsuit | 16 | every photo (2 at once) | 20 |
| image search: living rooms / road maps / plates of food | 35 / 30 / 43 | 0 / 0 / 0 | 17 / 18 / 17 |
| image search: women's business suits | 37 | 1, in one scan | 17 |

The GPU runs all 165 of 165 nodes; speed as before.

## The user's false-cover reports, once more (24 Dec 2026, evening: 6 new ones, 71 in all, 54 with an image)
Every model at its own balanced thresholds, level 2, on the stored crops. All 54 were covered when they were reported (beta2 to beta7).

| the user's tag | reports | f29f (beta7) | **f30b (beta8)** | five teachers |
|---|---|---|---|---|
| modest | 29 | 14 | **8** | 6 |
| man, dressed | 9 | 3 | **2** | 0 |
| no person | 8 | 1 | **0** | 0 |
| drawing | 4 | 1 | **0** | 0 |
| other | 4 | 2 | **1** | 0 |
| all | 54 | 21 | **11** | 6 |

- 12 reports are free now, 2 are covered again (a woman seen from behind in a story, .75, teachers .44; a close-up of an arm in a camera preview, .42, teachers .37).
- New ones: an empty beach (strong still .57, but "woman" .26 keeps it free), a round picture of a man at the sea, and two frames of a paused YouTube video with a man in a white shirt (one still covered: .39, teachers .01).
- **A video player over the picture is not what fools it** (`phone_look.player`, 120 training photos a group, plain -> with controls): covers of men 11.7 -> 4.2%, modest women 15.8 -> 8.3%, exposed women
  96.7 -> 93.3%. So it costs a little recall; the imitated screens of the next training have it (10%). On the same men a teacher covers 0 of 60: men are the phone model's own weak spot too.

## A label round on phone regions (24 Dec 2026, `ml/out/label_e`, 871 regions, 19 Haiku agents of ~130K tokens and ~6 minutes)
- Hidden controls: exposed found 33 of 38, not exposed kept 34 of 38. 770 usable rows, 33 dropped (may show a minor).
- 629 regions without a label where the teachers are unsure: exposed 0% / 6% / 16% / 20% / 44% / 62% where the teachers' strong is < .05 / .15 / .37 / .6 / .85 / 1. **In 96 the teachers would cover and the label says
  no** (another 52 with the teachers at >= .85 stay unknown); in 15 it is the other way round.
- 141 regions whose label the teachers contradict: the second label repeats the first in 105 (103 of them "not exposed": the teachers are wrong there) and agrees with the teachers in 36.
- Rows for the next teachers: `ml/build_ft14.py` (8,659, were 8,038).

## Nudity with a bit of reveal: three times fewer needless covers at level 1, without training (24 Dec 2026)
The nude output alone is a weak "no": on a photo of a sofa or a dressed woman it is low, but not always lower than the .05-.07 that 98% recall needs. `reveal` (anything exposed at all) is far surer about those.
Nude = (nude + .2 x reveal) / 1.2 in log-odds. Both outputs are linear in the same features, so this is only another last layer (`ml/mix_head.py`: f30b -> f30c); nothing changes in the app but the model file and its thresholds.
Five folds on the locked test (thresholds from four, numbers from the fifth), phone regions without a reason to cover / everything that is not nude:

| level 1 | nudity found | needless on phone regions | covered of all that is not nude |
|---|---|---|---|
| f30b balanced | 97.5 | 1.6 | 9.0 |
| f30c balanced | 98.1 | **0.6** | 7.2 |
| f30b strict | 99.6 | 6.3 | 19.5 |
| f30c strict | 99.4 | 4.2 | 21.5 (more swimwear: 40 -> 61%) |

- The same mix helps f29f and the average of the teachers (99% recall: 7.1 -> 4.3% of what is not nude), so it can also go into the teachers' answers (`train_long.py --nude-mix`).
- A size of .1-.25 is about the same; a regression on all 15 outputs is no better than this one number.
- At level 2 the same trick (strong + .15 casual) saves half a point and covers as many more bare shoulders: not used.
- Fitting the last layer again to the teachers on 16,941 phone regions changes nothing (4.1 -> 4.0 at 95% recall): what is left is in the features.

## A second view for close decisions: a third fewer needless covers at level 2, without training (24 Dec 2026)
A region whose decision would change if its scores moved by 1.5 (log-odds) is looked at again with 12% of every side cut off; the mean of the two answers decides (`ml/second_look.py`, app: `ModestyThresholds.isOpen`).
f30c = f30b with "nudity with a bit of reveal". Thresholds fitted together with the second view (`ml/calibrate_app.py f30c --look --folds`). All rows / five folds:

| locked v7 | nudity or level-2 content found | needless on phone regions | level 1: covered of all that is not nude |
|---|---|---|---|
| level 1 balanced: f30b, in the app | 98.1 / 97.6 | 1.8 / 1.6 | 8.5 / 8.5 |
| level 1 balanced: f30c + second view | 98.1 / 97.9 | **0.5 / 0.5** | **6.1 / 6.7** |
| level 2 balanced: f30b | 91.0 / 91.0 | 3.0 / 2.9 | |
| level 2 balanced: f30c + second view | 91.0 / 90.9 | **2.0 / 2.2** | |
| level 3 balanced: f30b -> f30c + second view | 85.1 -> 85.3 | 8.0 -> 6.9 (folds 8.2 -> 7.4) | |
| level 1 strict: f30b -> f30c + second view | 99.7 -> 99.6 | 5.6 -> 2.1 | 17.8 -> 13.9 |
| level 2 strict: f30b -> f30c + second view | 97.2 -> 97.2 (folds 96.6 -> 96.3) | 8.2 -> 6.6 (7.8 -> 6.6) | |

- Price: a second look for 13% of the test's phone regions (27% at strict), 5% of the 834 regions of real use; ~20 ms each on the Redmi.
- Real use (`ml/real_use.py --app`, the teachers judge): level 2 balanced keeps the same 50 of the teachers' 54 covers with 2 needless ones instead of 4; strict 36 instead of 48; level 1 covers 9 regions instead of 13, level 3 96
  instead of 114. The user's 54 reports: 11 covered at level 2 as before, 0 at level 1 (1), 23 at level 3 (26).
- At strict, level 2 covers more men (7.4 -> 15.4%) because its nudity threshold without a woman went down; every setting without that costs more elsewhere.
- How much to cut (folds, balanced level 2 needless): 5% 2.4, 8% 2.3, **12% 2.2**, 16% 2.8, 20% 2.9; mirrored 12% 2.2 but worse for men at strict; 12% and 16% together 2.3. Top half, bottom half and half resolution did not help.
- Level 2 may use a lower nudity threshold than level 1 since today: in one of the folds a single nude photo with a low `strong` pulled the strong threshold from .37 to .06 for everybody.

## Labels under guide v7: a limb without a clue to its owner (24 Dec 2026)
- 319 training regions whose label counted a woman although the description names only parts of a body, labeled again by Haiku (`ml/out/label_f`, controls 25 of 27): 168 of the 307 that were level 2 or 3 now have no reason to cover,
  129 of them "gender unknown". `ml/build_ft14.py` replaces the old labels.
- Test: 184 of 245 phone regions of the same kind looked at again (`ml/out/label_t8`): 27 "gender unknown" (three of them crowds of tiny people) and 8 more such crowds. A locked v8 needs the last 61 and a second vote.
- Contact sheets of 9 instead of single pictures (180 known answers, 2 Haiku votes): "no woman" for 42 of 60 men and wrongly for 2 of 100 women; "not exposed" wrongly for 6 of 50. ~1,600 tokens a picture against 2,600 for the full questions, so
  only the beaches go on sheets.
- App screens (MobileViews) against the test: 7,760 of 143,437 regions look like a test image, almost all of them blank; all are left out (`drop.json`).

## Locked test v8: guide v7 on the regions that show only parts of a body (25 Dec 2026)
245 phone regions whose old label may rest on a part of a body, two Haiku votes and a look by the main session at the 78 changes that both votes made (of the 27 that would have left level 2, 6 were kept and 9 put
aside as borderline: Haiku pairs miss bare backs and bellies together). v8 has 847 level-2 regions (v7: 873; 28 left, 2 came in) and 21 regions of the new kind "a limb without a clue to its owner" that must NOT be covered.
The new rule makes every model look worse on v8 than on v7; compare on v8 only. Thresholds refitted so that the new version catches at least what the app catches today:

| locked v8, all rows (five folds) | f30b, in the app | f30c + second view |
|---|---|---|
| level 1 balanced: nudity / covered of what is not nude / needless on phone regions | 98.1 / 8.5 / 2.3 | 98.1 / **6.1** / **0.6** (97.8 / 6.8 / 0.7) |
| level 2 balanced: level-2 content / needless | 91.9 / 3.8 | 92.0 / **2.8** (92.2 / 3.0) |
| level 3 balanced: level-3 content / needless | 88.2 / 9.1 | 88.2 / **8.1** (87.6 / 8.3) |
| level 1 strict | 99.7 / 17.7 / 6.5 | 99.6 / 13.9 / 2.6 (99.6 / 14.5 / 2.8) |
| level 2 strict | 97.2 / 9.4 | 97.1 / 6.9 (96.8 / 6.9) |
| level 3 strict | 95.5 / 16.8 | 95.2 / 16.2 |

- Limbs without a clue are covered at level 2 in 14 of 21 cases by the app's model, by the improved one and by the teachers alike: only labels fix this. Limbs that are clearly a woman's: 30, 29 and 30 of 37.
- Real use with these thresholds (made on v8, a hair stricter fit): see `ml/real_use.py --app`; level 2 balanced 2 needless regions instead of 4, 11 of the 54 reports as before.
- What is left at level 2 balanced on the dev half: 10 needless covers of 609 regions, and the teachers make only 2 of them, so there the phone model itself has to improve (f31); at strict and for men the teachers do.
- **Men, the whole round** (1,253 photos chosen because the teacher or the phone model covers them, `ml/kaggle_hard_people`; labels by Haiku, guide v7): the merged teacher would cover 1,130 at level 2 and 928 of those (82%) need no cover
  (753 without a woman, 175 with a modest one); the phone model 1,035, needless 836 (81%). It had 201 exposed women that the boxes of Open Images missed, 44 nude, 64 photos that may show a minor (dropped). Hidden known pictures: 40 of 56
  exposed found (the misses are small bellies and limbs that the new guide no longer counts), 54 of 56 harmless kept.
- **Legs and arms, the whole round** (1,653 close-ups cut by the boxes of Open Images, `ml/kaggle_limbs`; guide v7: a limb without a clue to its owner is not covered): legs: the merged teacher would cover 551, needless 69%
  (196 without a clue, 184 of a woman but not at level 2); the phone model 427, needless 64%, and it misses 20 of 174 exposed ones. Arms: 479, needless 81%; the phone model 387, needless 80%. 21 dropped (may show a minor).
  Hidden known pictures: 47 of 61 exposed found, 60 of 61 harmless kept.
- **Beaches, empty beaches and heads on contact sheets** (1,565 pictures, two votes each, 3 minutes and ~160k tokens for 270 pictures): crowded beaches where everybody is tiny: 449 agreed (cover nothing), 317 out because one of the two votes
  was not sure that there is no child in swimwear; beaches without people: 146 of 154 agreed, the teacher would cover 131 of them; women cut to the head: 312 agreed as not exposed, 178 where one vote was unsure (left out).
- **Women that the merged teacher is unsure about at level 2** (strong .15-.85; 800 of 132,354 Open Images women): only 24 of 780 (3%) are exposed at level 2, even of those at .6-.85 only one in ten. The main session looked at 20 of these: right in
  ~17, the others borderline necklines. **At level 3 half of what the teachers cover there is modest**: short sleeves, long dresses, small figures (guide of 23 Dec: sleeves never count). Of 20 that the teacher was sure of and the label called
  modest, the label was wrong in 6 of the 9 where the teacher saw bare shoulders (reveal >= .88) and in none of the other 11: `build_hard.shoulders` makes the first kind unknown.
- **Why level 3 is the weakest level:** the teachers' older rows hold 11,308 women at level 3 and only 2,452 modest ones, and no bare arm that is allowed. On v8 (phone regions, best rule for each) the average of the teachers gives 6.6% needless
  covers at 88% recall and 11.6% at 95%, f30b 8.9% and 16.9%: the teachers have to learn it first.

## f30d: level 3 fitted on our own labels, without training (25 Dec 2026)
The phone models only copy the teachers, and at level 3 the teachers are behind the labels. So the last layer's rows of `casual` and `reveal` were fitted again on 8,884 phone regions with labels of our own
(`ml/head_feats.py`, `ml/refit_head.py`: logistic regression that starts from the old answer, pulled to it). Judged out of fold, folds by search word:
- casual: needless answers at 88% / 95% recall 8.4 -> 7.6% / 20.5 -> 16.6%; reveal: 6.1 -> 5.5% / 12.8 -> 13.0%.
- `strong` (level 2) gains nothing out of fold (4.9 -> 4.9-5.2%, 9.8 -> 9.6-10.8%): left alone, although on the locked test it looked like a gain.
- 1,920 inputs of the head instead of the 256 of its last layer: casual 7.0% / 17.5%, reveal 5.5% / 12.4%: about the same. The 3,789 hard photos in the fit help on hard photos and cost a little on phone regions: left out.
- Paired bootstrap on the locked test (phone regions, equal recall): 8.9 -> 8.1% at 88% recall (-1.3..-0.3 points), 16.9 -> 15.1% at 95% (-2.6..-1.0).

`ml/calibrate_app.py` now fits level by level and then tries the thresholds around the best round with the app's exact rule (before, one round was taken for all levels together). The inner views were scored again: those of
24 Dec had been cut a pixel differently, and one pixel moves a close score by up to .5. Compare rows below only with each other:

| locked v8, all rows (five folds) | f30b, in the app | f30d + second view |
|---|---|---|
| level 1 balanced: nudity / covered of what is not nude / needless on phone regions | 98.1 / 8.5 / 2.3 | 98.1 / **6.8** / **0.9** (97.5 / 7.0 / 0.8) |
| level 2 balanced: level-2 content / needless | 91.9 / 3.8 | 92.0 / **2.9** (92.4 / 2.9) |
| level 3 balanced: level-3 content / needless | 88.2 / 9.1 | 88.2 / **7.5** (86.8 / 7.7); f30c with the same views 88.8 / 8.4 |
| level 1 strict | 99.7 / 17.7 / 6.5 | 99.6 / 14.4 / 2.9 (99.4 / 14.6 / 2.8) |
| level 2 strict | 97.2 / 9.4 | 97.2 / 6.9 (96.6 / 6.8) |
| level 3 strict | 95.5 / 16.8 | 95.2 / **14.4** (94.7 / 14.1); f30c 95.5 / 16.2 |
| level 3 relaxed | 83.4 / 6.3 | 83.1 / **5.0** (82.3 / 5.4); f30c 83.1 / 6.1 |

Real use (834 regions, 54 reports), f30b -> f30d: level 3 covers 114 -> 92 regions (strict 139 -> 131), reports 26 -> 24; level 2 needless 4 -> 3 (strict 48 -> 32), reports 11 -> 11 (strict 26 -> 21).
The same refit belongs after every student from now on (f31 too): cheap, and the phone model learns from the labels in no other way (`--trust 0`: only the teachers teach).

Tried on the same day, out of fold on the labeled phone regions, no gain, don't repeat: a gate on "is there a woman" (today's output or one fitted on our labels: level 2 at 97% recall 9.75 -> 9.74%, no-person regions included);
training the last convolution and the head together on our labels, held to the old answers (`strong` 4.8 / 9.7% -> 5.1-5.3 / 10.3-11.1%; casual 8.4 / 20.5 -> 7.2-7.7 / 17.3-18.4%, no better than the last layer alone).
So at level 2 our labels are used up for the features that the phone model has: more has to come from the long training (f31) and better teachers.

## The free searches of 25 Dec: app screens and more women
- 135,677 regions of 14,118 Android apps (MobileViews): the phone model is suspicious of 2.7% and covers 1.4%; 349 of these 1,887 are needless for the merged teacher (strong < .15), and it is unsure about 2,281. 1,010 are to be labeled.
- 40,000 more Open Images women that nobody had looked at: of the 8,000 most suspicious the merged teacher is unsure or probably wrong about 5,776; 1,600 are to be labeled.
- **App screens, the first 1,010 regions looked at by Haiku** (973 usable; hidden known pictures: 33 of 42 exposed ones found, 39 of 42 harmless ones kept): the merged teacher would cover 519 at level 2, needless 331 (64%), 177 of
  them without a woman; the phone model 433, needless 252 (58%), 144 without a woman: drawings, icons, game art, dark screens, legs behind a login form, product pictures. **On app screens the teachers are far too sure of themselves:**
  strong .6-.8 is exposed in 13%, .8-.95 in 60%, .95-1 in 86% of the cases; woman .6-.8 in 32%. They have hardly any app screens in their training rows, so this is where new labels teach the most. The other 1,700 regions that they are
  unsure about, and 100 that only the phone model covers, came in a second round (`ml/kaggle_hard_apps2`).
- **App screens, the other 1,800** (1,735 usable; known pictures: 56 of 74 exposed ones, 72 of 74 harmless ones): the merged teacher would cover 739 at level 2, needless 613 (83%), 373 of them without a woman; it misses 5 of 131. The phone model 624,
  needless 515, 340 without a woman; it misses 22. Strong .6-.8 is exposed in 19%, .8-.95 in 43%, .95-1 in 87%. With the first round and the 349 that the teachers clear by themselves, at least 1,116 of the phone model's 1,887 covers on these screens
  are needless (.8% of all regions). 43 disputed ones seen by the main session: 26 labels right, 15 unclear, 2 wrong.
- The label against a nearly sure teacher (strong >= .8 and "not exposed", 72 regions), looked at by the main session: 4 labels wrong (a bare midriff behind a line of text, thighs under a login form), 14 unclear, 54 right.
  `checked.json` next to the round's labels holds these answers and wins over the masks of `ml/build_hard.py`.
- **More women, 1,561 of 1,600 usable** (39 may show a minor; known pictures: 49 of 65 and 61 of 64): the merged teacher would cover 688 at level 2, needless 635 (92%), and misses 8 of 61 exposed ones; the phone model 653, needless 602.
  They were picked where the teacher is unsure (strong .3-.85) or covers at level 3 only: strong .37-.6 is exposed in 3%, .6-.95 in 14%. Of the 786 that it would cover at level 3 only, 73% are modest. 824 modest women with labels, against
  2,452 in all of the teachers' older rows. Of 138 disputed ones (strong >= .74) seen by the main session, 17 are unclear, the others modest.

## f30g: level 2 fitted on app screens and hard photos too, without training (25 Dec 2026)
f30g = f30d with the last layer's row of `strong` (level 2) fitted on the 8,884 phone regions and on 8,632 pictures of the labeling rounds of 24-25 Dec (2,743 app regions, 5,889 hard photos):
`ml/refit_head.py ... --targets t_strong --also hard2.npz=...`. On phone regions alone this row had gained nothing; there it still gains nothing out of fold (needless at 88% / 95% recall 3.6 -> 3.7% / 7.0 -> 6.9%), but
at the threshold that finds 95% there, needless answers on app regions fall from 18.5 to 12.2% (found 86 -> 84%) and on hard photos from 25.9 to 11.9% (found 83 -> 77%). (The model's own suspicion picked those pictures, which
flatters any other model; the count below is the fair one.)

| locked v8, all rows (five folds) | f30b, in the app | f30d + second view | f30g + second view |
|---|---|---|---|
| level 1 balanced: nudity / covered of what is not nude / needless on phone regions | 98.1 / 8.5 / 2.3 | 98.1 / 6.8 / .9 | 98.1 / 6.8 / .9 (97.5 / 7.0 / .8) |
| level 2 balanced: level-2 content / needless | 91.9 / 3.8 | 92.0 / 2.9 | 92.2 / **2.6** (92.2 / 2.7) |
| level 3 balanced: level-3 content / needless | 88.2 / 9.1 | 88.2 / 7.5 | 88.2 / 7.4 (86.8 / 7.7) |
| level 1 strict | 99.7 / 17.7 / 6.5 | 99.6 / 14.4 / 2.9 | 99.6 / 14.4 / 2.9 (99.4 / 14.6) |
| level 2 strict | 97.2 / 9.4 | 97.2 / 6.9 | 97.1 / **6.2** (96.3 / 6.4) |
| level 3 strict | 95.5 / 16.8 | 95.2 / 14.4 | 95.2 / 14.3 (94.1 / 14.4) |
| level 2 relaxed | 87.5 / 2.3 | 87.6 / 1.8 | 87.6 / **1.3** (87.6 / 1.4) |

- Paired bootstrap, needless covers on phone regions, f30b -> f30g: level 2 balanced -1.24 points (-1.82..-.66), strict -3.14 (-4.03..-2.29), relaxed -1.02 (-1.42..-.62); level 3 balanced -1.64 (-2.42..-.93), strict -2.48 (-3.46..-1.52).
  f30d -> f30g: level 2 balanced -.35 (-.71..-.04), strict -.62 (-1.06..-.22). What it finds does not change.
- **The user's reports** (61 with an image, 7 new ones), covered at level 2: f30b 15, f30d 15, **f30g 9** (3 of them needless for the teachers); strict 31 -> 26 -> 22, relaxed 10 -> 10 -> 6; level 3 31 -> 28 -> 26. A new kind among them: drawn
  horses score .39 for nudity and stay covered at every level; two of the five teachers are wrong there too.
- Real use (834 regions, the teachers cover 54): level 2 balanced 54 -> 53 -> 51 covers (needless 4 -> 3 -> 3), strict 102 -> 86 -> 85, level 3 114 -> 92 -> 91.
- **All 135,677 app regions** (`ml/kaggle_app_count`, one view): level 2 balanced f30b 1,370, f30d 1,329, f30g 1,195 covers, of those labeled needless 726, 696, 601 and exposed 295, 292, 289; strict 2,528, 2,265, 1,992; relaxed 947, 856,
  731 (needless 438 -> 296, exposed 279 -> 269); level 1 balanced 916 -> 584 -> 584.
- What needless covers f30g has left at level 2 balanced on phone regions: no person 24 of 1,538 (16 by `strong` alone, 5 by the nudity gate), modest women 26 of 557, men 8 of 163; at strict 17 of the 24 men by the nudity gate alone.

Tried on top of it and rejected:
- Level 3 (casual, reveal) or `woman` fitted on the new pictures too (f30e, f30f): worse on phone regions, and men covered 4-5 -> 11%, because the nudity rule uses `woman`.
- A second view that looks mostly at what would be covered (margins of 1.5 / 0, 3 / 0 and 2.5 / .75 log-odds above / below the threshold instead of 1.5 / 1.5): level 2 needless, folds, balanced 3.4, 3.3, 2.6% against 2.7%, strict 7.4, 7.3, 6.6% against 6.4%.
  By shape they are spread (level 2 balanced: .8% of the strips wider than 3:1, 5.1% of the photos 1.05-1.5 times as wide as high): no rule to be had.
- The whole head (1,920 -> 256 -> 15) trained on all labels: `strong` 3.4 / 5.35 / 7.8% needless at 88 / 92 / 95% recall against 3.7 / 5.1 / 6.9% of the last layer alone. Another threshold for small regions: no difference.
- **`nude` fitted on phone regions, the new pictures and 12,837 training photos with a nudity label** (f30h). Out of fold it looked great (phone regions 13.6 -> 4.6% needless at 98% of the pool's nudity), on the locked test it covered more men
  (level 1 balanced 5.5 -> 21%, strict 11 -> 57%): the pool's labels are wrong for men. Without the 877 doubtful ones it is a tie: balanced 6.8 -> 6.1% covered of what is not nude (folds 7.0 -> 6.4), strict 14.4 -> 15.5 (folds 14.6 -> 15.8).
  Lesson: "out of fold" on a pool of our own photos says nothing when the pool's labels are wrong; the locked test caught it.
- **Commons categories are not labels:** of 1,519 photos that are nude by their category, 83 are certainly not (hikers without shoes, judo, lifeguards, boats) and 145 doubtful, nearly all of them in `ext_commons2`; 387 made-up phone screens show them. Students before
  f30 learned from these; the teachers leave both sets out, only 18 of the corrected rows are theirs. `ml/build_fix.py` writes `fix_old.json`, `ml/kaggle_ft14` applies it.

## A quarter of Fashionpedia's "level 2" labels were wrong (25 Dec 2026, `ml/audit_old.py`)
The teachers' older rows (62,437) hold 7,503 yeses for level 2, half of them (3,812) from Fashionpedia's clothes attributes ("mini", "plunging", ...). The teachers know these by heart (.95-1), so their own doubt says nothing.
A linear model on public SigLIP vectors that never saw a label of the row's source (Fashionpedia) or fold (the others) doubted 3,989 rows; Haiku looked at 2,917 of them (22 parts), the rest follows.
- **1,108 Fashionpedia "women" that look like none: 561 are clothes without anybody** (flat, on a hanger, a mannequin) **and 509 are men in T-shirts**; a woman in about 29. By eye (120 pictures): right nearly everywhere.
- **1,809 doubted level 2 labels: Haiku calls four of five of Fashionpedia's not exposed** (tunics over leggings, coats, hoodies, dresses to the knee). 701 turned off, 60 on, 442 now unknown.
- Rule: a label is turned around only when both say so and the independent score is sure (< .3 or >= .8), else it becomes unknown. Four pictures to a sheet (`label_round.py make ... --grid`) cost 2.5 times less than one by one, but
  Haiku finds only 23 of 34 exposed controls on them (34 of 34 modest ones right): good enough against a second judge, not for new labels.
- With the 1,803 made-up phone screens that show these photos, 4,294 rows change (`fix_old.json`, read by `ml/kaggle_ft14`).
- **What it did to the app's model:** at the threshold that finds 95% on phone regions, f30's `strong` answers yes to 87% of the 751 modest women among them and to 23% of the clothes and men.

## The teachers call art and plants nude (25 Dec 2026, `ml/kaggle_oi_fetch8`, `ml/kaggle_hard_more`)
Drawings, statues, posters, dolls and pictures without anybody, picked because a teacher or f30b would cover them, looked at by Haiku nine to a sheet, the doubtful ones twice (the second time with the question "does it show a nude figure?", `--art`):
of 4,310 that are neither nude nor exposed the teachers (merged ft8 + ft10 + ft12) give nudity over .07 to 75% (drawings) and 95% (no person), over .5 to 8% and 40%. Elephants, penguins, plants and maps get .92-.99. No label in the older rows said "a drawing
without nudity" or "an object that looks like skin". They are in the next teachers' rows (nude = 0); nude paintings as the other side come from `ml/kaggle_commons_art`.

## The last layer has nothing more to give (25 Dec 2026)
f30g covers 1,195 of 135,677 regions of app screens at level 2 balanced (`ml/app_eval.py`): exposed 285, drawings and figures 250, level-3 content 170, no person 141, modest women 58, men 15, not labeled 276. Most drawings and objects (172 of 250 + 141)
come in by the nudity rule alone; only 8 of the 285 exposed ones need it.
- Fitted again with 12,000 more labels (`strong` and `nude`; both views of every picture, `refit_head.py --two`), out of fold at equal recall (88 / 95%): app regions 21.1 / 38.9 -> 15.6 / 26.5% needless, hard photos 34.9 / 63.4 -> 22.7 / 37.2%, phone regions 3.6 / 7.0 -> 3.6 / 7.7%.
  App screens: level 1 balanced 584 -> 431 covers, level 2 balanced 1,195 -> 1,050-1,150, strict 1,992 -> 1,620-1,710.
- **But the locked test, the reports and the real-use screens do not move:** level 2 balanced 92.2 / 2.6 -> 92.0-92.4 / 3.0-3.2, level 1 6.8 -> 7.3% of what is not nude, reports 9 -> 9-10 of 61. With the `woman` row fitted too: men 11 -> 28% at level 1 strict. Not shipped.
- A quarter of the hard labels gives most of the gain (photos at 90% recall 46.8 -> 32.5%, all of them 30.3%): more labels help the teachers, not this layer.
- One output for the whole decision (exposed or nude) instead of the rule of three: worse (needless 7% at the same recalls, because nude men need a low threshold).
- **Thresholds:** two last layers that were equal on the locked test covered 1,139 and 1,277 app regions, by the luck of the nudity thresholds. `calibrate_app.py --apps CKPT` lets covers on app screens count when thresholds are chosen (the recalls still come from the locked test).

## 25 Dec 2026: a teacher that was never fine-tuned makes the average better

The five teachers learned the same rows by heart, wrong labels included, so their mistakes are the same mistakes. A linear layer on the vector of the PUBLIC SigLIP network, with a strong pull to zero
(`ml/probe_teacher.py`, "lp1"), is alone about as good as ft8, but errs elsewhere. Needless covers on the locked v8 test, level 2 on phone regions at 92 / 95 / 97 / 98% recall, nudity on everything at 98 / 99 / 99.5%:

| teacher | dev level 2 | dev nudity | test level 2 | test nudity |
|---|---|---|---|---|
| five teachers (as in f30) | 2.2 3.7 5.3 6.1 | 4.3 6.6 9.2 | 1.7 3.1 4.5 5.6 | 2.8 11.8 18.0 |
| lp1 alone | 2.7 4.0 4.1 5.6 | 9.2 16.6 21.9 | 3.6 4.6 6.9 8.0 | 6.5 17.0 18.3 |
| five + lp1 with weight .3 | 1.3 1.3 3.0 4.9 | 4.8 7.2 7.8 | 1.7 2.6 3.4 5.3 | 2.1 8.2 16.4 |
| five + lp1 with weight .45 | 1.1 1.6 2.5 2.5 | 4.2 7.7 10.2 | 1.4 2.4 3.6 4.8 | 2.8 7.5 14.7 |
| ONE network: mean weights of ft8, ft10, ft12 | 1.3 2.2 4.5 5.3 | 4.4 8.7 15.3 | 2.5 3.8 4.7 6.3 | 7.9 25.2 40.7 |
| ONE network: the same + 25% public network and lp1's layer | 1.0 1.0 1.3 9.2 | 4.1 6.1 10.2 | 2.7 4.0 4.8 5.7 | 3.0 13.5 20.3 |
| ONE network: the same + 40% | 1.0 1.1 1.1 9.6 | 4.2 7.7 9.1 | 2.5 3.6 5.6 5.8 | 3.9 13.5 18.6 |

- Weight .3 against the five, dev and test together at 97%: -1.35 points [-2.35, -0.13] (paired bootstrap); dev and test point the same way, neither is significant alone. The gain hardly depends on the pull (.002-.03), the weight
  of the phone rows (1-10) or of the hard pictures (0-3).
- The user's 61 false-cover reports at equal recall: at 92% (nudity 97%) the five cover 5, with the judge 3; at 97% (99%) 15 and 8. Part of that is selection: the reports come from a phone model that learned from the five.
- The corrected old labels alone (`ml/audit_old.py`) lift the judge from .9876 to .9894; needless covers at 92% 4.5 -> 3.4%.
- Averaging WEIGHTS with the public network repairs the nudity of an averaged network (25.2 -> 13.5% at 99%): one network is then nearly as good as five. For the long training that means fewer teacher networks for the same quality.

## A second teacher that was never fine-tuned, and two merged networks instead of five (25 Dec 2026, locked v8)
Needless covers in %, level 2 on phone regions at recall 92/95/97/98, nudity on everything at 98/99/99.5. `lp2` = public SigLIP 2 base (224) + one linear layer (`ml/probe_teacher.py`: 44,618 older rows, 8,884 phone rows,
12,545 hard pictures). `A` = one network with the mean weights of ft8 + ft10 + ft12 + public SigLIP with lp1's layer (1:1:1:1); `B` = ft11 + ft13 + public SigLIP 2 with lp2's layer (3:3:2) (`ml/merge_teachers.py`).

| Teacher | networks | dev level 2 | dev nudity | test level 2 | test nudity |
|---|---|---|---|---|---|
| five fine-tuned teachers (f30's) | 5 | 2.2 / 3.7 / 5.3 / 6.1 | 4.3 / 6.6 / 9.2 | 1.7 / 3.1 / 4.5 / 5.6 | 2.8 / 11.8 / 18.0 |
| lp1 alone | 1 | 2.7 / 4.0 / 4.1 / 5.6 | 9.2 / 16.6 / 21.9 | 3.6 / 4.6 / 6.9 / 8.0 | 6.5 / 17.0 / 18.3 |
| **lp2 alone** | 1 | 1.4 / 2.7 / 3.5 / 6.5 | 7.1 / 13.0 / 15.4 | 2.1 / 3.4 / 4.4 / 5.3 | 9.9 / 14.5 / 17.1 |
| five + lp1 and lp2 (x.45) | 7 | 1.3 / 1.3 / 1.6 / 2.5 | 3.9 / 5.8 / 8.5 | 1.3 / 2.1 / 3.5 / 4.0 | 2.1 / 8.4 / 12.9 |
| A | 1 | 1.0 / 1.0 / 1.3 / 9.2 | 4.1 / 6.1 / 10.2 | 2.7 / 4.0 / 4.8 / 5.7 | 3.0 / 13.5 / 20.3 |
| B | 1 | 1.6 / 3.8 / 8.3 / 9.4 | 2.3 / 6.4 / 12.9 | 2.1 / 3.6 / 4.9 / 6.2 | 3.0 / 4.8 / 6.9 |
| A + B | 2 | 1.3 / 1.8 / 2.1 / 2.7 | 3.5 / 5.9 / 8.2 | 1.8 / 3.4 / 4.3 / 5.5 | 2.1 / 8.4 / 13.0 |
| **A + B + lp2 (35:35:30)** | 3 | 1.0 / 1.3 / 1.8 / 2.4 | 2.8 / 6.3 / 8.9 | 1.2 / 2.8 / 4.2 / 5.2 | 2.5 / 7.6 / 9.4 |

- A public network that never saw our pictures, with a linear layer on corrected labels, is as good at level 2 as five fine-tuned teachers together; only nudity needs the fine-tuned ones. Fine-tuning mostly learned our wrong labels.
- Three networks are better than f30's five and cost three fifths of the time in the long training. More of the public network in B (half instead of a quarter) changes nothing that is outside the noise.
- lp1 does not depend on how a picture is made smaller (Hugging Face's way or torchvision's): the same numbers within .8 points.

## A bigger public network as one more judge (26 Dec 2026, locked v8)
`lpL` = public SigLIP 2 large (patch 16, 256 px, 3.5x the weights of base, ~4.6x its time) + one linear layer on 25,268 older rows, 8,884 phone rows and 7,532 hard pictures; `lp2s` = the base one (224 px) on the same rows. Needless covers in %, as above.

| Teacher | dev level 2 (92/95/97/98) | dev nudity (98/99/99.5) | test level 2 | test nudity |
|---|---|---|---|---|
| lp2s (base) | 1.4 / 2.4 / 3.3 / 5.4 | 9.5 / 14.4 / 18.2 | 2.2 / 3.4 / 4.3 / 5.6 | 8.1 / 13.4 / 14.3 |
| lpL (large) | 1.3 / 2.5 / 4.0 / 5.7 | 3.4 / 12.9 / 14.7 | 2.9 / 3.9 / 5.0 / 5.8 | 5.2 / 6.1 / 8.8 |
| A + B + lp2 (35:35:30, today's teachers) | 1.0 / 1.3 / 1.8 / 2.5 | 2.9 / 6.2 / 8.6 | 1.2 / 2.8 / 4.2 / 5.2 | 2.5 / 7.7 / 9.3 |
| A + B + lpL (35:35:30) | 1.0 / 1.0 / 1.3 / 2.9 | 3.0 / 4.6 / 7.4 | 1.5 / 2.6 / 3.4 / 4.9 | 1.9 / 4.9 / 7.0 |
| **A + B + lpL (25:25:50)** | 0.8 / 1.1 / 1.3 / 3.7 | 2.6 / 4.7 / 8.1 | 1.3 / 2.3 / 3.1 / 4.1 | 2.3 / 4.0 / 5.4 |

- Alone, the large network is no better at level 2 and better at nudity. Next to the fine-tuned ones it is worth more than another base network: a quarter fewer needless covers at 97% on test, and 40% fewer for nudity at 99.5%.
- It is too slow to teach the student view by view (52 views a second with A and B on one T4, a third of the need). To use it: teach a base-size network from the whole committee, then the student from that one.

## The new teachers ft14-ft18: only the one with larger pictures helps (26 Dec 2026, locked v8, DEV part only)
Trained on 26 Dec with 14,439 more hard pictures and 4,900 corrected older labels (`ml/kaggle_ft14`). Mean needless covers at level 2 (recall 95, 97, 98% on phone regions: 135 exposed, 628 others) and at nudity (98, 99, 99.5%; 312 / 1,601);
in brackets the paired 95% interval against the committee of 25 Dec. `ml/out/auto/boot_eval.py`.

| | level 2 | nudity |
|---|---|---|
| old ones alone (ft8, ft10-ft13) | 8.9 - 15.3 | 9.4 - 13.0 |
| ft14 / ft16 (from the public weights) | 15.9 / 14.3 | 10.6 / 19.2 |
| ft17 / ft18 (three short epochs from merged old ones) | 6.5 / 8.9 | 6.9 / 13.1 |
| ft15 (320 px) | 8.8 | 11.9 |
| A = ft8+ft10+ft12+lp1, one network | 3.8 | 6.8 |
| **A17 = ft8+ft10+ft12+ft17 x3+lp1, one network** | **2.3** | **5.8** |
| A2 = ft14+ft17+lp1, B2 = ft16+ft18+lp2 | 4.5, 7.8 | 7.7, 6.4 |
| committee of 25 Dec: A + B + lp2 | 1.86 | 5.87 |
| A2 + B2 + lp2 | 2.02 (-.8, +4.8) | 6.5 (-.6, +1.5) |
| A + ft15 + lp2 (40:30:30) | 1.11 (-1.4, 0) | 5.8 (-1.7, +1.2) |
| **A17 + ft15 + lp2 (40:30:30): teaches f31** | **1.06** (-1.3, +.9) | **5.1** (-2.1, +.4) |
| A17 + ft15 + the large public network | 1.27 (-1.5, +.6) | 4.0 (-3.3, -.3)* |

- More labels of hard pictures did not make a teacher better by itself: ft14 and ft16 are no better than the old ones. A short training from merged weights (ft17) is far better than a full one from the public weights, and merging it in helps again.
- What helps is another view of the picture (320 px) and another network (the large public one, at nudity; too slow to run beside the training).
- The intervals are wide: 135 exposed regions decide. Chosen on DEV; the TEST part was not looked at.

## f31 at step 35,000 of 45,000: a third fewer needless covers than f30b, before any refit (26 Dec 2026, locked v9, DEV part only)
f30b goes on for 45,000 steps of 512 views with the committee above (`long-f31full`, two T4s, 6.4 hours; ended by a race in the trainer at ~38,000, `long-f31rest` finishes it). Distance from the teachers on pictures it never saw
(`kl` = all outputs, `strong`/`nude` = share of covers on which they disagree, %):

| step | phone kl | phone strong | public kl | public strong | public nude | app screens kl | look-alikes kl | look-alikes strong |
|---|---|---|---|---|---|---|---|---|
| 0 (f30b) | 58.5 | 6.92 | 63.9 | 6.66 | 7.80 | 12.7 | 42.3 | 8.45 |
| 5,000 | 62.0 | 13.12 | 42.7 | 5.12 | 12.30 | 9.2 | 38.0 | 8.02 |
| 20,000 | 51.8 | 7.91 | | | 3.60 | | | |
| 35,000 | 51.9 | 7.45 | 35.2 | 3.24 | 5.63 | 6.0 | 32.5 | 6.27 |

The learning rate falls to the end, and `gap_new` still fell fastest there (.0738 -> .0668 in the last 3,000 steps), so the remaining 10,000 steps are worth their two hours.

Needless covers at level 2, one view, no refit, thresholds at equal recall (1,012 pictures that must stay open; paired bootstrap against f30b):

| recall | f30b | f31 at 35,000 | difference, points |
|---|---|---|---|
| 90% | 4.0 | 2.8 | -1.2 (-2.3, 0.0) |
| 95% | 6.4 | **3.9** | -2.6 (-4.0, -1.1)* |
| 98% | 9.5 | **6.0** | -3.5 (-5.0, -1.9)* |

At 95%: no person 20 -> 11 of 717, modest women 29 -> 16 of 235, men 12 -> 6 of 35. With the app's present thresholds: level 1 99.7 -> 99.0% recall, level 2 96.7% both, needless covers 9.0 -> 6.8%.
Measured before two men with a thong went back to nudity in v9 (two rows of 1,960): the final weights are compared again, with f30g, after the refit.

## f31 at step 35,000 after the refit, against the model on the phone (27 Dec 2026, locked v10)
`k35g` = f31 at 35,000 of 45,000 steps, level 3 fitted on our labels of phone regions (women3 and women4 included), then level 2 on these and 17,383 hard pictures (`ml/refit_head.py`). No `mix_head.py`: f31's teachers were
mixed already, and a second mix covered 23% instead of 16% of what is not nude at strict level 1. `f30g` = the app (0.6.1). Both with the second view; five folds (thresholds from four, numbers from the fifth).
Found / needless covers in %; for levels 2 and 3 on phone regions (in brackets: no person, modest women, men), for level 1 on everything that is not nude.

| | f30g (the app) | k35g | paid-launch target |
|---|---|---|---|
| strict, level 1 | 99.3 / 8.8 | 99.5 / 8.6 | 99.5 / 25 |
| strict, level 2 | 96.6 / 5.9 (2.7, 12.2, 14.2) | 96.6 / **4.5** (2.1, 10.1, 8.0) | 97 / 20 |
| strict, level 3 | 94.5 / 14.1 | 93.9 / 13.8 | |
| balanced, level 1 | 98.2 / 4.1 | 97.6 / 3.4 | |
| balanced, level 2 | 91.9 / 2.0 (1.3, 3.6, 3.1) | 91.9 / 1.9 (1.2, 3.2, 3.7) | |
| balanced, level 3 | 87.6 / 7.2 | 87.6 / 6.8 | |
| relaxed, level 1 | 95.9 / 2.6 | 95.8 / 2.2 | |
| relaxed, level 2 | 87.3 / 1.2 | 87.9 / 1.0 | |
| relaxed, level 3 | 80.7 / 5.1 | 83.1 / 4.2 | |

Real use, each with its own thresholds (fitted on v9; `ml/real_use.py`: 834 regions of the user's screens with the teachers as judges, and the user's 61 false-cover reports):

| | f30g | k35g |
|---|---|---|
| needless covers of 780 regions, level 2: strict / balanced | 32 / 3 | **13** / 2 |
| of the 54 regions that the teachers cover: strict / balanced | 53 / 48 | 51 / 48 |
| reports covered at level 2: strict / balanced / relaxed | 22 / 9 / 6 | 18 / **5** / 5 |
| reports covered at level 3 | 41 / 26 / 21 | 29 / 19 / 16 |
| reports covered at level 1 | 7 / 4 / 1 | 3 / 1 / 1 |

- **By place, level 2 at equal recall (90/95/97%):** the user's own phone (46 exposed, 373 not) 3.2 / 7.8 / 13.9 -> 1.6 / 1.9 / 2.4; search results of the test part (515 / 1,630) 2.0 / 3.9 / 4.9 -> 1.7 / 4.5 / 6.9: no gain there
  (against f30b -.1 points, -1.2 .. +.9). The public network `lp2` has 1.5 / 2.8 / 4.2 on them, so search results are where the phone model still lags behind its teachers.
- **To watch:** nude regions of search results found at level 1: strict 55 -> 54 of 56, balanced 53 -> 50, relaxed 51 -> 49.
- **A handful of wrong test labels made f31 look worse.** On v9 it covered 22.7% of the men at strict level 2 instead of f30g's 16.0%, and I told the user that it is weaker there. At equal recall both separate nude men from others equally well; the
  threshold hung on about six "nude" rows. I looked at 118 rows that a phone model disputes: 16 labels were wrong or cannot be told (a woodcut, a photo of surgery, a microscope picture, a swimwear catalogue cut above the chest, tiny swimmers), see
  `ml/locked_test.py`, v10. With right labels f31 covers fewer men than f30g (8.0 against 14.2). Before a model is called worse, look at the few rows that set its threshold.

## Where f31 is still weak: phone pictures it never saw, and modestly dressed women at level 3 (27 Dec 2026, no test rows used)
**It knows the phone regions of its training by heart.** Distance from its own three teachers (1/1000 nat, mean of six outputs, 95% interval over searches) on regions with a woman; "needless" = share of what the teachers call fine
(strong < .15) that is covered at the threshold that keeps 95% of what they call exposed (> .5):

| | f30b | f31 at 35,000 |
|---|---|---|
| trained on (200 regions of 108 searches) | 26.8 [21, 34], needless 0% | **13.0** [10, 16], needless 0% |
| never seen (240 regions of 19 held-out searches) | 100.3 [73, 130], needless 18% | **90.6** [67, 117], needless 24% |

- Public photos never had such a gap (f30b, 24 Dec: 34.5 trained on, 40.6 not). The reason is in the numbers of the run: 15,244 phone regions got 20% of the views, so each was shown in ~24 different cuts, ~10 times each; each of the
  692,000 public photos in ~2 cuts. The run's own exam says the same: on unseen phone searches nothing moved after step 20,000 (51.8 -> 51.9), on unseen public photos it went on (39.9 -> 35.2).
- **So on phone pictures neither more steps nor a bigger student is what is missing: the small one can follow its teachers almost perfectly there. Missing are different pictures** (or views that do not repeat: two pictures mixed into one, as in
  "a good teacher is patient and consistent"; our trainer never did that). It fits the learning curve of 24 Dec (9 / 27 / 72 searches: 37 / 34 / 30% needless).
- The hardest unseen searches: swimwear hauls 256, wrestling 189, pool vlogs 152, couples 113, surfers 106; the easiest: grocery haul 9, infographic 10, a fashion magazine 10.
- f31 did get closer on the phone regions of the locked test too (DEV, none of their 141 searches is in the training; f30b -> f31): exposed 84 -> 46, bare shoulders 70 -> 46, modest women 58 -> 39, nobody 43 -> 33, about as close as on
  internet photos of the same kind (68, 45, 98, 23). The held-out searches are simply harder ones.

**Level 3 is where the student is furthest from its teachers.** Needless covers on phone regions (DEV) at 80 / 88 / 95% of what is level 3 only, in brackets of modestly dressed women alone:

| f30g (the app) | k35g | f31's teachers together | the best of them alone (A17) |
|---|---|---|---|
| 4.9 / 7.6 / 16.4 (14.0 / 21.3 / 43.8) | 4.0 / 6.7 / 16.3 (11.1 / 19.6 / 49.4) | **2.0 / 4.0 / 8.9** (5.1 / 11.5 / 27.2) | 2.0 / 4.4 / 15.0 |

Twice the needless covers of its teachers. More views of one picture (mirror, other cuts) were tried on 24-25 Dec: no gain. If the final weights keep this gap, level 3 gets more weight in the next training.

## f31 at step 35,000 on app screens and on pictures of web pages (27 Dec 2026)
- **App screens (`ml/app_eval.py`, 135,677 regions of 2024 Android apps, features from `ml/kaggle_app_feats/f31`): a third of the needless covers, and no less found.** Covers of f30g (the phone's model) -> k35g:

  | level, sensitivity | all covers | exposed | level 3 content | modest women | drawn or a figure | no person | not labeled |
  |---|---|---|---|---|---|---|---|
  | 1 balanced | 584 -> 150 | 63 -> 26 | 48 -> 32 | 23 -> 6 | 178 -> 29 | 94 -> 21 | 167 -> 31 |
  | 2 balanced | 1,195 -> 768 | 285 -> 297 | 170 -> 147 | 58 -> 32 | 250 -> 53 | 141 -> 61 | 276 -> 168 |
  | 2 strict | 1,992 -> 1,251 | 315 -> 310 | 249 -> 242 | 120 -> 96 | 467 -> 103 | 283 -> 121 | 527 -> 363 |
  | 3 balanced | 1,826 -> 1,301 | 307 -> 311 | 311 -> 321 | 153 -> 127 | 338 -> 73 | 172 -> 76 | 525 -> 379 |

  Caution: f31 trained on 132,663 of these regions (with the teachers' answers, not these labels), f30b did not.
- **Pictures of web pages (`ml/kaggle_web_fetch/probe`, COYO-700M by theme, 1,811 after the child gate; nobody trained on them): almost nothing needless, but it says no where the teachers say yes.**
  Teachers = A17 (ft8, ft10, ft12, 3 x ft17, the head on public skin sets). Of 215 that they call exposed, k35g at .323 finds 65% (swimwear 89%, underwear 77%, sport 67%, gowns 50%, fashion 41%); of 1,478 that they do not, it covers .2%.
- **Three of four of these "misses" are mistakes of the teachers** (24 looked at): a corset, a swimsuit and a bikini top without a body, a tank top with leggings, a jacket, a drawing of a leg, gowns that belong to level 3 only.
  Real misses: tiny bathers in a boat, a surfer, a woman in a bath. So about 88% are really found at the balanced setting. **Web pictures must not go into the student's training with these teachers' answers as they are:** a quarter of their "exposed" is wrong
  there. First they need labels for the pictures on which student and teachers disagree (clothes without a person, sleeveless tops).

## Where the needless covers of real life come from: the nudity threshold, and emojis (27 Dec 2026, night)
- **More than half of them go through the suspicion of nudity, not through clothes.** Locked v10, phone regions, level 2 balanced: 30 of k35g's 56 needless covers (f30g 22 of 56); at least 8 of the user's last 15 reports.
- **The nudity thresholds of the app were set by wrong labels.** They were fitted on v8; on v10 (16 nudity labels right since tonight, thongs at level 2 since v9) the same targets (balanced: 98% at level 1, 99% at level 2) are reached with much higher ones.
  f30g, balanced: `t_nude` .095 -> .23, `t_nude_l2` .055 -> .23, `t_nude_no_woman_l2` .18 -> .23; `t_strong` stays. Strict changes at level 1 only (.031 -> .073). **The model on the phone, only with these numbers (`ml/out/auto/duo/f30g_v10.json`):**

  | f30g, balanced | thresholds in the app | fitted on v10 |
  |---|---|---|
  | needless on the test's phone regions (2,256), level 1 / level 2 | 19 / 56 | **2 / 42** |
  | covers on 135,677 regions of app screens, level 1 / level 2 | 584 / 1,195 | **232 / 881** |
  | of these at level 2: exposed, modest women, drawn, no person | 285, 58, 250, 141 | 279, 32, 157, 77 |
  | nudity found of 614 (phone screens: of 52), level 1 | 610 (52) | 602 (51) |
  | the user's 61 reports still covered, level 1 / 2 / 3 | 4 / 9 / 26 | 1 / 8 / 24 |

- **On the locked test's dev half almost nothing is left at level 2 balanced:** 5 needless of 628 (f31 at 35,000, thresholds of v10), all of them cuts of a bare leg or a tiny person. What the user still meets are rare kinds that the test does not hold. The next measure has to be
  what the phone really covers (the cover log, only when the user asks).
- **Emojis were never in any training.** Three of the user's 65 reports are the same folded-hands emoji on WhatsApp's dark background. 1,320 made-up chat regions with one emoji: at level 2 balanced f30g covers 9.5% of people and hands on dark (6.9% on light, other emojis .6%), k35g 7.3%
  (4.6%, .4%). `ml/emoji_regions.py` makes such regions (a quarter of the emojis only for the test).
  The last layer alone cannot repair it (`ml/edit_head.py`, ridge, real pictures held in place): gently 3.0 -> 2.2% of unseen emojis at level 2 and no price; strongly .5%, but men at strict level 2 8 -> 20% needless. So: the map learns that an emoji is no photo
  (pasted into its training views since tonight), and the next training of the classifier gets them as pictures of nobody.
- **A second phone model as the second opinion does not help** (close decisions of k35g averaged with f30g, five folds, needless at level 2 balanced / strict): 1.9 / 4.5% alone, 1.7 / 4.8% with both views of f30g, 1.8 / 5.0% both models on everything; even a teacher as the second opinion 1.7 / 4.5%.

## Photos that are only partly on the screen, 72 new nude pictures, and thresholds by app (27 Dec 2026)

All with f31r (f31 at step 35,000, head fitted again, thresholds of v10), level 2.

**Cut photos.** 1,100 modest and 564 strong phone regions of the locked test, each cut to its top or bottom 35% / 60%, scored with the app's own rule (two views). A modest photo that comes in from below is covered at some moment in 3.2%
of the cases on the test part (1.6% when only the whole photo counts) and in 1.7% on dev (.7%); from above 6.3% / 2.4%. With one view it would be 4.7%. A stricter rule for cut photos (thresholds +1 in log-odds) takes a third of
that (2.2% / 1.0%), but 7 (test) to 12 (dev) of 100 strong photos would then be covered only later. Not done: recall first. Scripts: `ml/out/auto/duo/{cuts,cuts2,cuts_read2}.py`.

**New pictures nobody trained on.** 691 of Wikimedia Commons (`ml/fetch_test_more.py`), 302 left after the child gate; the 240 of the nude categories labeled by two Haiku votes on sheets (25 more deleted unviewed for one doubt about age), 157 with equal answers.
Not in the locked test yet (`ml/data/test_more/labels_a.jsonl`).

| covered, balanced (strict) | f30g as on the phone | f30g, thresholds of v10 | f31r |
|---|---|---|---|
| nude, level 1, of 72 | 72 (72) | 71 (72) | 72 (72) |
| implied nudity, level 1, of 18 | 18 (18) | 18 (18) | 17 (18) |
| men who show no nudity, level 1, of 45 | 21 (24) | 7 (9) | 7 (10) |
| men who show no nudity, level 2, of 45 | 11 (36) | 7 (36) | 10 (13) |

So the new thresholds do not lose nudity on pictures from outside the test, and the new model covers a third as many shirtless men at the strict setting.

**Thresholds by app?** In the real-use list (834 regions of 118 screens) WhatsApp has 257 regions, 2 with anything exposed: a higher threshold there would cost nearly nothing. But the new model covers nothing there for nothing at the balanced setting already
(3 of 834 in all, YouTube), so the list is too small to choose a number by. Look again after the next reports.

## f31's final weights: the next model of the app (27 Dec 2026, morning)
`f31g` = the last averaged weights of `long-f31end` (45,000 steps, 23 million views), levels 2 and 3 fitted again on our labels (`ml/judge_student.sh`, 17 minutes). Locked v10, five folds, second view; found / needless in %, for levels 2 and 3 on phone
regions (in brackets: no person, modest women, men), for level 1 on everything that is not nude.

| | f30g (the app, 0.6.1) | f31r (step 35,000) | **f31g (final)** | paid-launch target |
|---|---|---|---|---|
| strict, level 1 | 99.3 / 8.8 | 99.5 / 8.6 | 99.3 / **6.6** | 99.5 / 25 |
| strict, level 2 | 96.6 / 5.9 (2.7, 12.2, 14.2) | 96.6 / 4.5 (2.1, 10.1, 8.0) | 96.6 / 4.6 (2.3, 10.1, 7.4) | 97 / 20 |
| strict, level 3 | 94.5 / 14.1 | 93.9 / 13.8 | 93.9 / 14.3 | |
| balanced, level 1 | 98.2 / 4.1 | 97.6 / 3.4 | 97.6 / **2.9** | |
| balanced, level 2 | 91.9 / 2.0 (1.3, 3.6, 3.1) | 91.9 / 1.9 (1.2, 3.2, 3.7) | 91.8 / 1.7 (.9, 3.2, 3.7) | |
| balanced, level 3 | 87.6 / 7.2 | 87.6 / 6.8 | 87.9 / 7.3 (1.8, 23.0, 5.6) | |
| relaxed, level 2 | 87.3 / 1.2 | 87.9 / 1.0 | 87.7 / 1.0 | |
| relaxed, level 3 | 80.7 / 5.1 | 83.1 / 4.2 | 83.1 / 4.4 | |

- **On the locked test the last 10,000 steps changed nothing** beyond a few needless covers at level 1. On our labeled pictures outside it (out of fold) the final weights are about a tenth better: needless at 88 / 95% found on phone regions strong 4.2 / 10.0 -> 3.5 / 8.6,
  casual 7.8 / 17.6 -> 7.0 / 16.1, reveal 6.1 / 13.8 -> 5.5 / 12.3; app regions 9.9 -> 8.7 (found 92.9 -> 94.5); hard photos 15.9 -> 13.8 (found 88.7 -> 87.3). So f31g it is.
- **More steps help only on photos of the kind it has many of.** Distance from the teachers on held-out pictures at step 0 / 5,000 / 20,000 / 35,000 / 45,000: phone searches 58.5 / 62.0 / 51.8 / 51.9 / 49.3, public photos 63.9 / 42.7 / 39.9 / 35.2 / 33.4, app screens
  12.7 / 9.2 / 6.6 / 6.2 / 5.9, imitated screens 42.3 / 38.0 / 36.0 / 33.4 / 30.6.
- **Real use** (780 regions that the teachers do not cover, 54 that they do, 61 false-cover reports), strict / balanced: needless at level 2 f30g 32 / 3, f31r 13 / 3, f31g 26 / 2; found 53 / 48, 51 / 48, 52 / 49; reports still covered at level 2 22 / 9, 20 / 6, 18 / 9, at level 3
  41 / 26, 29 / 20, 32 / 21, at level 1 7 / 4, 1 / 1, 2 / 1.
- **The 72 new nude pictures** (above): all found at level 1 at every setting but relaxed (71). Men who show no nudity, of 45, balanced, level 1 / 2: 6 / 7 (f30g as on the phone 21 / 11).

**A public collection that nobody trained on** (`markandey14/nsfw_detection_xl` on Hugging Face, MIT; two random samples, 389 "explicit" and 280 "harmless" left after the child gate). The pictures were only read into memory, nobody looked at them, only scores were kept
(`ml/out/auto/pub`). Judges: the mean of three teachers (ft13, ft15, ft17) on every picture. Balanced setting, missed / needless:

| | f30g as on the phone | f30g, thresholds of v10 | f31r | **f31g** |
|---|---|---|---|---|
| surely nude (teachers >= .8), 274: missed at level 1 | 3 | 4 | 4 | **3** |
| nude (>= .5), 298: missed at level 1 | 7 | 10 | 8 | 7 |
| nudity < .2: covered at level 1 | 13.0% | 6.4% | 3.8% | **3.5%** |
| exposed (>= .5), 397: missed at level 2 | 17 | 19 | 19 | 20 |
| nothing exposed (< .1), 238: covered at level 2 | 10 | 5 | 1 | **1** |
| no level 3 either, 223: covered at level 3 | 11 | 9 | 1 | **1** |
| the same at the strict setting: levels 2 / 3 | 26 / 30 | 26 / 30 | 6 / 5 | 5 / 6 |

As much found and a tenth of the needless covers. It also settles a doubt: the higher nudity thresholds of v10 lose nothing here.

**App screens** (135,677 regions of 2024 Android apps, 2,743 labeled; `ml/app_eval.py`, one view), f30g as on the phone -> f31g:

| level, sensitivity | all covers | exposed | level 3 content | modest women | men | drawn or a figure | no person | not labeled |
|---|---|---|---|---|---|---|---|---|
| 1 balanced | 584 -> 90 | 63 -> 17 | 48 -> 19 | 23 -> 1 | 11 -> 2 | 178 -> 21 | 94 -> 10 | 167 -> 20 |
| 2 balanced | 1,195 -> 696 | 285 -> 299 | 170 -> 150 | 58 -> 31 | 15 -> 4 | 250 -> 40 | 141 -> 39 | 276 -> 133 |
| 2 strict | 1,992 -> 1,053 | 315 -> 312 | 249 -> 234 | 120 -> 78 | 31 -> 13 | 467 -> 82 | 283 -> 87 | 527 -> 247 |
| 3 balanced | 1,826 -> 1,267 | 307 -> 315 | 311 -> 324 | 153 -> 139 | 20 -> 11 | 338 -> 65 | 172 -> 55 | 525 -> 358 |

A quarter of the needless covers at level 2 (464 -> 114 of the labeled ones) and more of the exposed found. (f31 trained on most of these regions with the teachers' answers, f30g did not: the public collection above is the cleaner proof.)
Emojis nobody trained on (level 2 balanced): people and hands 3.0%, others .8%, as f31r; they come into the next training as pictures of nobody.

**What does not help any more (dev half, 628 modest / 130 strong / 125 level-3 phone regions, f31r):**
- *More views of a picture.* Needless at 97 / 92% of strong: one view 4.5 / 2.1, two (the app) 2.1 / 1.1, with the mirror image 2.4 / 1.8, four 2.4 / .8, six 2.7 / 1.3; the teachers 1.0 / .8. Level 3 at 95 / 88%: 7.0 / 3.2, 6.7 / 3.2, 6.5 / 2.7, 5.9 / 3.2,
  6.7 / 3.3; the teachers 4.3 / 1.9. All inside the noise. So a factor of two at most is left to learn from these teachers.
- *Another rule for nudity.* At level 2 only 8 of 28 needless covers (balanced) and 19 of 102 (strict) come from the nudity output alone, and it holds 10 of 52 nude phone regions that nothing else would find. No threshold of its own for small pictures either.

## Locked test v11: the labels of level 3, and new thresholds for it (27 Dec 2026)
At level 3 nearly all needless covers are modestly dressed women (f31g, balanced, v10: 125 of 556). So the 161 phone regions whose level-3 label the phone models and two teachers dispute were looked at (contact sheets, main session).
- **15 clear mistakes**: 8 strapless or off-the-shoulder dresses and 5 necklines, slits or leggings had been called modest, 2 regions had been called level 3 for nothing. Changed.
- **87 pictures of two searches for crowds** (a summer festival, a full beach): every person in them is tiny. The guide asks the skin questions only from 1/6 of the picture's height on, and the labelers had split 32 to 53. They now have `slice: crowd` and count at levels 1 and 2 only.
  They were a tenth of the level-3 positives and among the hardest ones, so they had set the app's level-3 thresholds.
- **142 new photos** from Wikimedia Commons (set `commons3`, half dev, half test by series): 81 nude or implied, 61 that show no nudity, mostly men. Two Haiku votes agreed on each.

Five folds on v11, second view, found / needless in %, thresholds fitted for the same share found:

| | f30g (the app, 0.6.1) | **f31g (next)** |
|---|---|---|
| strict, level 1 | 99.4 / 9.2 | 99.4 / **6.9** |
| strict, level 2 | 96.6 / 5.6 | 96.6 / **4.5** |
| strict, level 3 (modest women) | 93.8 / 11.8 (33.3) | 94.4 / **10.9** (33.9) |
| balanced, level 1 | 97.7 / 4.0 | 97.6 / **3.3** |
| balanced, level 2 | 91.8 / 1.8 | 91.9 / 1.6 |
| balanced, level 3 (modest women) | 87.4 / 5.2 (14.7) | 87.7 / 5.0 (15.5) |
| relaxed, level 3 | 83.5 / 3.4 | 81.2 / 2.8 |

- **New thresholds of f31g** (`ml/out/app_assets_062/modesty_320.json`): level 3 balanced reveal .10 -> .13, casual .30 -> .42; strict .035 -> .09 and .07 -> .11; relaxed casual .42 -> .70; level 1 balanced .2315 -> .2058 (the new nudity rows). On v11, all rows, balanced: found 90.5 -> 88.5%, needless 6.1 -> 4.9%
  (f30g as on the phone 89.4 / 6.1); strict 96.4 -> 95.2%, 13.6 -> 10.6% (96.1 / 13.0).
- Real use (834 regions, 61 false-cover reports), level 3, strict / balanced / relaxed: covers f30g 131 / 91 / 80, f31g 119 / 88 / 78 -> 95 / 84 / 64; reports 41 / 26 / 21, 32 / 21 / 18 -> 28 / 20 / 16. Levels 1 and 2 did not move. The public collection: nothing lost (nude missed at level 1, balanced, 9 -> 8 of 302).
- App screens (135,677 regions), level 3, f30g as on the phone -> f31g with these thresholds: balanced 1,826 -> 1,185 covers (modest women 153 -> 116, drawn 338 -> 59, no person 172 -> 49; exposed found 307 -> 314, level 3 311 -> 318), strict 3,023 -> 1,575 (272 -> 196, 576 -> 97, 337 -> 95).
- **At level 3 f31g is no better than f30g on photos of women.** What it gained is at levels 1 and 2, on drawings and on what has no person.

**A short sleeve is what the phone model takes for a bare shoulder.** By its own "bare upper arm" answer it covers (v10, balanced) 1% of the modest women below .1, 13% at .1-.3, 61% at .3-.6, 76% at .6-.9, all of them above. No rule from its zone answers and no other fit of the last layer helps.
So who is wrong, the teachers or the phone model? The women of the locked phone regions (v11 without crowds, 357 at level 3 and 490 modest ones; casual or reveal, whichever is higher), modest women covered when 80 / 88 / 95% of level 3 is found:

| | dev | test | all | area under the curve | only a short sleeve, covered at 88% |
|---|---|---|---|---|---|
| A17 (five teachers in one) | 1.9 / 3.2 / 13.5 | 6.3 / 10.8 / 27.5 | 4.1 / 9.4 / 24.1 | .963 | 4 of 42 |
| ft15 (320 px) | 3.8 / 9.6 / 31.4 | 8.4 / 12.6 / 31.4 | 6.5 / 11.6 / 31.6 | .952 | 7 |
| lp2 (never fine-tuned, fitted on old labels) | 12.8 / 19.2 / 48.1 | 9.9 / 20.4 / 36.5 | 10.4 / 20.2 / 43.1 | .927 | 27 |
| **their mixture, f31's teachers** | 1.3 / 5.8 / 18.6 | 5.4 / 9.0 / 26.6 | **3.5 / 8.0 / 24.1** | **.966** | **7** |
| the mixture without lp2 | .0 / 5.1 / 15.4 | 5.4 / 9.9 / 26.3 | 4.3 / 8.4 / 21.0 | .966 | 5 |
| f31g (the phone) | 7.1 / 21.2 / 32.7 | 8.7 / 17.4 / 37.1 | 8.2 / 20.4 / 35.1 | .937 | 19 |
| f30g (the phone) | 7.1 / 16.7 / 42.3 | 8.4 / 19.8 / 34.7 | 8.6 / 18.0 / 37.1 | .934 | 19 |

- **The teachers know that a short sleeve is not covered; the phone model did not learn it from them.** A factor of two to three at level 3 is there to be had, more than at level 2. So no new training of the teachers: the next student sees more dressed women (`ml/kaggle_social`: fashion from shops, models, Instagram), level 3 weighs
  more in its loss (`casual` had only .7), and women about whom level 3 has something to say get a share of every batch of their own (`--strata`, third number).
- lp1 and lp2 were fitted on older labels in which a short sleeve still counted (`ml/probe_teacher.py`, 25 Dec: a mistake). Fitted again with these labels as unknown or as a firm no, lp1 covers 25 instead of 35 of 56 such women (v10) and 26 instead of 29% of the modest ones. In the mixture it does not matter.
- At 95% found the best teachers cover a quarter of the modest women too. Necklines and shoulders at the border are what is left there, and the labels of the test themselves are not sure about them.
- **A second network for the close decisions** (f30g beside f31g, instead of or besides the nearer view) stays inside the noise: needless at level 2 at 92 / 97% 1.6 / 5.3 -> 1.4 / 5.6, level 3 at 88 / 95% 5.0 / 10.7 -> 4.4 / 9.9. Not worth 3.5 MB and a second network in memory.

**Real use was counted wrongly until now: 438 of its 834 regions are profile pictures and icons that the app never asks the model about** (both sides <= 92 dp, `FilterService.isAvatarSized`). One of them, seen on 17 screens of the chat list, was two thirds of the needless covers at strict.
`ml/real_use.py` leaves them out now (older numbers in this file still have them). 396 regions of 118 screens, needless covers (the older five teachers judge; at level 3 their casual or reveal >= .5):

| | strict, level 2 | balanced, level 2 | relaxed, level 2 | strict, level 3 | balanced, level 3 | relaxed, level 3 |
|---|---|---|---|---|---|---|
| f30g, the phone today | 10 (found 51 of 52) | 3 (46) | 2 (43) | 12 (61 of 61) | 3 (59) | 1 (54) |
| **f31g with the thresholds of v11** | **6** (50) | **2** (47) | 2 (44) | **5** (61) | **1** (59) | 1 (56) |

- So on whole screens of the user a needless cover is rare already: at balanced one or two in 118 screens. What he reports comes from more screens than these, and from moments that still pictures do not show (photos cut by the edge, motion, a finder that glues).
- The locked test has 207 such tiny regions too (14 of its 644 level-2 positives). Fitted without them the thresholds stay the same (strict, level 3) or move by a hair (balanced t_strong .107 -> .122), five folds inside .3 points: left as they are.
- The user's 61 reports, level 2, balanced: 9 are still covered. Two are narrow strips at the side of a carousel (the app covers such strips only for nudity since 24 Dec), two are one tiny runner in a tank top, and the rest are a chat-list picture glued to an icon, a screenshot of a chat, a beige skirt that
  looks like skin, a woman from behind in jeans with a piece of the neighbour photo, and a cartoon of two brown horses.

## Four new photo maps from 29,304 public screens (27 Dec 2026, `ml/cellmap_big.py`, `modesty-map-train-full`, two T4s, 1.5 h)
13,219 web pages and 11,045 app screens with boxes, 5,040 app screens with the map teachers' answers only, 4,000 made-up screens; emojis pasted on every third view; 1.6M views for each net; no private screen. Regions the app would get, missed photos / extra area:

| map @ threshold | MACs | phonetest (265) | WhatsApp chats (31) | web (370) | MobileViews (643) |
|---|---|---|---|---|---|
| `ph5` @.25 (the spike today) | 87M | 1 / 11.0% | **2 / 6.0%** | 19 / 9.8% | **14** / 24.2% |
| w24 @.3 (the same net) | 87M | 0 / 11.2% | 4 / 9.3% | 18 / 9.7% | 20 / 14.8% |
| w24 @.4 | | 0 / 9.0% | 5 / 7.6% | 20 / 7.8% | 26 / 12.3% |
| map55 @.4 | 55M | 1 / 9.4% | 4 / 8.8% | 19 / 7.2% | 29 / 11.5% |
| map100 @.3 | 115M | 0 / 13.9% | 4 / 10.7% | 18 / 8.3% | 16 / 14.8% |
| map100 @.4 | | 0 / 11.2% | 4 / 8.4% | 18 / 7.0% | 23 / 12.5% |
| map180 @.4 | 203M | 1 / 8.5% | 5 / 7.7% | 18 / 7.1% | 26 / 11.0% |

- **Better everywhere but in WhatsApp**, whose wallpapers and bubbles they never saw: a quarter to a half less extra area on web pages and in other apps at about the same misses, and phone screens as good as `ph5`, which was trained on them. A box fits its photo (IoU >= .7) on web pages in 72% (map180) against 61%.
- The size of the net hardly matters (w24 has 29 thousand weights, map180 452 thousand): the screens do.
- Speed on this PC, one XNNPACK thread: `ph5` 3.4 ms, map55 4.5, map100 4.6, map180 7.7 (`ph5` takes 7.3 ms on the Redmi, so map100 about 10).
- **Emojis: today's maps take a third of the emojis of a chat for a photo** and hand them to the model (485 test emojis of 60-230 px on the user's test chats: `ph5` 33% of hands and people, 29% of the others; `ph2b_d4` 44%, 35%), `ml/out/auto/duo/emoji_map.py`.
- Map and model together on the user's 118 real screens (`ml/map_real_use.py`, new; f31g with its thresholds, the older five teachers judge), needless covers / photos found: `ph5` level 2 strict 3 / 51 of 54, balanced 1 / 46, level 3 balanced 1 / 58 of 62; `ph2b_d4` 5 / 49, 2 / 46, 2 / 58.

**map100 trained on at home** (10 epochs, 27 minutes on this PC, on the user's 2,590 phone screens, which stay here, made-up screens and emojis; `ml/out/cellmap_m100p/last.pt`). Missed photos in all / those over 92 dp, which are the only ones the app sends to the model (`cellmap_compare.py` prints both now):

| map @ threshold | MobileViews (643) | WhatsApp (31) | phonetest (265) | web (370) | over 92 dp, all | emojis taken for a photo, hands and people / others |
|---|---|---|---|---|---|---|
| `ph5` @.25 (the spike today) | 14 / 5, extra 24.2% | 2 / 0, 6.0% | 1 / 1, 11.0% | 19 / 19, 9.8% | 25 | 33% / 29% |
| **map100p @.2** | 19 / 2, 15.1% | 3 / 0, 6.7% | 0 / 0, 10.0% | 17 / 17, 7.8% | **19** | 24% / 19% |
| map100p @.25 | 21 / 4, 12.9% | 4 / 0, 4.8% | 1 / 1, 8.3% | 20 / 20, 6.9% | 25 | 17% / 15% |

- **map100p @.2 is the next map of the spike:** at .25 it misses as many photos as `ph5` with a quarter to a half less extra area; .2 finds six more (recall comes first) and still adds less than `ph5` everywhere but in WhatsApp (+.7, inside the noise). The mean of the public and the home weights is no better.
- With the phone model on the user's 118 real screens (f31g, level 2 strict / balanced, level 3 strict / balanced): found 52 / 47 / 61 / 58 instead of 51 / 46 / 60 / 58, needless 5 / 1 / 4 / 2 instead of 3 / 1 / 6 / 1, and a fifth fewer regions for the model (226 instead of 277; WhatsApp 11 instead of 22).
- **Needless covers of two maps must be counted by place, not by cut.** Counted by cut, the new map had 3 needless covers at level 2 balanced against 1 and looked worse. All but one lay on photos that `ph5` covers too: the teachers' `strong` fell from .39 to .26 or from .30 to .26 because the cut moved by 20 to 60 px. `map_real_use.py` now takes
  a place as right when the teachers cover any map's cut of it. It also knows the app's rule for side strips of a carousel (nudity only).
- Export: 866 KB, the same numbers as torch (difference .00001), 8.7 ms on the Redmi against 7.4 for `ph5` (XNNPACK, 4 threads, `tools/bench_cellmap.sh`; on the GPU 13.0 against 10.4). Assets with the sidecar (`pad` 32): `ml/out/app_assets_map100p/`. In the spike since 27 Dec 11:13 (0.6.3); 52 scans of YouTube there without an error.

## The first eight reports on f31g + map100p (0.6.3, 27 Dec 2026, level 2 balanced)

Seven needless covers and one miss, all from the user's phone; one picture was dropped by the child gate and nobody saw it. `strong` of the phone model as reported, against the teachers' on the same cut (cover from .107):

| report | what it is | phone model | teachers | why |
|---|---|---|---|---|
| WhatsApp status, whole screen | woman in a sweatshirt cutting an onion | .40 | .18 | model; both unsure (one teacher .93) |
| Chrome | hand on dough, taken for nudity | nude .34 | nude .01 | model; on the saved file only .07 |
| WhatsApp, small round picture | dark sleeveless-looking top | .15 | .01 | model; second view only |
| WhatsApp, a screenshot of a page | modest dress, and at the edge half a woman in swimwear | .95 | .99 | right about the edge, but it covered the whole screen: the app |
| Facebook reel | long white dress, mirror | .36 | .06 | model |
| WhatsApp status with an ad | long skirt, long sleeves | .19 | .11 | model, at the threshold |
| WhatsApp, **missed** | long dress, thin straps, deep neckline | .31 | .69 | the app never asked: the user had to draw the box |

- The four modest women and the hand lie under the teachers' own bar (`strong` .265, nude .05, `ml/real_use.py`), so the teachers would cover none of them: this is what f32 trains on. The reports stay test data.
- **An opened picture that is a screenshot** (`Screenshot.kt`, 0.6.4): the tree gives one image, so a small photo in it was judged together with everything around it. Now the map's photos in it are judged one by one, unless one of them is 60% of the picture.
  Made-up screens from the locked test (level 2 balanced, 120 each, `ml/out/auto/duo/wa_split.py`): exposed photo + modest photo in a white feed 92 -> 110 covered; exposed photo that fills the viewer 111 -> 110 (one lost); two modest photos 4 -> 2 screens covered.
  On the ten old and new reports of a whole WhatsApp picture it helps little: 6 -> 5 covered at level 2 balanced, 8 -> 7 at level 3, 7 -> 7 and 9 -> 9 strict, and one of those left is covered in part. Seven of the ten are one photo, where only a better model helps.
- **The miss is not the model's and not this rule's.** The dress is covered at levels 2 and 3, balanced and strict, as the drawn box and as a whole screen with black, dark or white around it (`fn_check.py`), and all three maps find it. A drawn box means the app had no region there.
  Found by reading the code: with any list on a WhatsApp screen only the images inside the list counted, so a photo opened above a strip of thumbnails was dropped and nothing asked the map. Fixed in `WhatsAppPhotos.kt`; **that this was the user's screen is a guess**, no screen structure was saved. To check on the phone.

## The two looks are joined in the best way already, and a third look adds nothing (27 Dec 2026, f31g, locked v11)

Two of the reports above were covered only because of the nearer view, so its rule was looked at again. Phone regions over 302 px with a possible woman, needless covers at equal found, threshold from four fifths and numbers from the last (20 splits), every region looked at twice; in brackets the 95% interval of the paired difference to the app's rule (`ml/out/auto/duo/combine.py`, `combine3.py`).

| | level 2 at 92% | level 2 at 97% | level 3 at 88% | level 3 at 94% |
|---|---|---|---|---|
| first view only | 2.5 (0 to +2.0) | 5.5 (-.2 to +3.4) | 4.9 (-.7 to +2.5) | 9.8 (-2.8 to +2.8) |
| **first + 12% nearer, mean (the app)** | **1.4** | **4.0** | **4.2** | **10.1** |
| + mirrored | 1.5 (-.4 to +.9) | 4.1 (-1.3 to +1.0) | 3.7 (-1.2 to +.5) | 9.8 (-1.6 to +1.1) |
| + mirrored and nearer | 1.4 (-.7 to +.3) | 4.4 (-.9 to +1.8) | 5.0 (-.4 to +1.6) | 11.0 (-.9 to +2.4) |
| seven views (also 25% nearer, upper and lower four fifths) | 1.4 (-.7 to +.3) | 3.8 (-1.6 to +.8) | 4.8 (-.8 to +1.6) | 9.6 (-2.4 to +2.3) |

- Eight other ways to join the two views (one of them alone, 2/3 and 1/3 weights, the lower, the higher, the mean minus a part of the gap, the mean of the shares) are the same or worse. Both views have to agree ("the lower"): 2.0 against 1.6% at 92%, so that is not the way to fewer needless covers either.
- No third view: it would cost time on the phone and gives nothing. What is left of the needless covers is the model's, not the noise of one look.

## f32: f31's final weights + pictures of social networks (27 Dec 2026, 30,000 steps, 5.3 h on two T4s, one of them for the teachers)
163,777 new pictures (`ml/kaggle_social`, 30% of the views) and 10,328 emojis (1%), more weight on level 3 (`ml/kaggle_long/f32.py`). **A draw with f31g, but for the new kind of picture.** Weights `ml/out/f32/f32g.pt`, thresholds `f32g.json`.

The run's own exam, teachers as judges, pictures it never saw: needless covers (%) at 93-99% of what they cover at level 2, start (f31's weights) -> end: social pictures 5.9 -> **1.64**, phone regions 6.13 -> 5.58, public photos 2.1 -> 2.54, in imitated screens
4.94 -> 5.23; nudity on public photos 5.25 -> 4.94. At step 25,000 phone regions still stood at 7.21: only the last steps, with the low learning rate, tell.

Locked v11, needless covers at equal found, both views, paired bootstrap (`ml/out/auto/duo/equal.py`):

| | f31g | f32g | difference, 95% |
|---|---|---|---|
| level 1 at 97 / 99% | 2.8 / 4.3 | 2.6 / 5.2 | -.7 to +.7 / -1.6 to +4.8 |
| level 2 at 88 / 92 / 96.6% | .8 / 1.5 / 4.5 | .8 / 1.6 / 4.7 | -.4 to +.3 / -.7 to +.8 / -5.5 to +2.6 |
| level 3 at 80 / 88 / 94.4% | 2.6 / 4.7 / 11.1 | 2.4 / 4.8 / 10.2 | -.9 to +.9 / -1.4 to +1.8 / -4.2 to +1.8 |

- Five folds, found / needless: balanced level 1 97.8 / 3.4 (f31g 97.6 / 3.3), level 2 91.9 / 1.8 (91.9 / 1.6), level 3 88.0 / 4.4 (87.7 / 5.0); strict 99.3 / **12.3** (99.4 / 6.9), 96.6 / 4.9 (96.6 / 4.5), 95.0 / 10.4 (94.4 / 10.9).
- The user's 118 screens, balanced: level 2 finds 45 of 52 (f31g 47), needless 2 (2); level 3 covers 57 regions (60). His 61 older reports: level 2 10 (9), level 3 17 (20).
- **The six false covers of 27 Dec (f31g, level 2 balanced, all six covered on the phone): f32g covers one**, the screenshot of a page that the teachers cover too, and still covers the dress that was missed; at level 3 four of the six. They were picked by f31g's own errors,
  so any other model of the same quality loses some of them: this is not the measure of the gain.
- Not proposed for the phone: no gain where nothing was picked, two exposed regions fewer found on his screens, strict level 1 worse. It is the start of the next runs.

## f33: blending two pictures does not help on phone pictures (27 Dec 2026, two short runs of 6,500 steps, 1.4 h each on two T4s)
Both start from f32's final weights with f32's recipe and half its learning rate; one difference, `--mix` 0 or .5 (`ml/kaggle_long/f33.py`). The run's own exam, teachers as judges, pictures it never saw: needless covers (%), in brackets the mean distance from the teachers.

| | start (f32) | end, no blending | end, blending |
|---|---|---|---|
| phone regions (1,664) | 5.58 (48.1) | **5.69 (50.2)** | 7.66 (51.5) |
| social pictures (2,080) | 1.64 (27.1) | 2.60 (28.3) | 2.64 (27.7) |
| public photos (5,966) | 2.54 (36.5) | 3.79 (38.5) | 2.68 (37.8) |
| in imitated screens | 5.23 (30.7) | 7.85 (34.1) | 7.20 (33.1) |
| nudity on public photos | 4.94 | 14.12 | 13.54 |

- On phone regions, the measure that was set before the runs, blending is worse in both numbers. Elsewhere it is a little closer to the teachers. No confidence interval was computed; neither run goes on to the locked test, because neither beats its own start.
- **Both ended worse than they started.** A short run that opens again with a high learning rate first loses what the long one had polished, and 6,500 steps do not bring it back (nudity worst). So such a pair compares two recipes with each other only, and a recipe has to be judged in a full run.

## Guide v9 without a training: f31g's level 2 fitted again, `f31v9h` (27 Dec 2026, locked v12)
Locked v12 = v11 with 67 rows (51 phone regions) of one bare belly or upper thigh alone moved to level 3. Only the `strong` output was fitted again (`refit_head.py --guide v9`, phone regions + the hard pictures with their zone answers, `ml/out/auto/list_hard_all_v9.json`:
`list_hard_all.json` has no zones, so `to_v9` passed its 1,588 level-2 rows by). Thresholds keep what the app finds today under the new labels (`ml/out/auto/v12/cal.py`). Weights `ml/out/f31/f31v9h.pt`, thresholds `f31v9h.json`.

| balanced, level 2 | f31g (the app) | f31v9h |
|---|---|---|
| locked v12, five folds: found / needless on phone regions | 92.2 / 1.6% | 91.9 / **1.2%** |
| the same, strict | 96.6 / 4.6% | 96.6 / 3.9% |
| 135,677 app regions: modest women / no person / exposed | 31 / 39 / 299 | **20 / 30** / 293 |
| the user's 61 older reports covered | 9 | **5** |
| the user's 118 screens: of the teachers' 52 (old guide) / needless | 47 / 2 | 44 / 1 |
| today's first six false covers, scored on the PC from the saved picture | 3 (the phone had covered all six) | 1, and the missed dress is still covered |
| **one bare belly or thigh alone, still covered at level 2** | 45 of 51 | **40 of 51** (relaxed 41 -> 31) |

- At equal found on phone regions over 302 px the gain is inside the noise (92%: -.25, -.73 to +.15; 96.6%: -.72, -1.99 to 0); every other check points the same way. Levels 1 and 3 are untouched (level 3: 89.0 / 5.3% both).
- Of the four screen regions that are no longer covered two are a bare thigh alone, as decided, one of which the teachers would not cover either; two are real level-2 pictures close to the threshold (seen by numbers only).
- **The new definition itself hardly arrives: four of five such pictures stay covered at level 2.** The phone model copied teachers that learned "a belly is level 2"; a last layer cannot undo it. That needs teachers under guide v9 and a full training of the phone model.
- The one-third cut measured before (1.93 -> 1.31%, training labels, out of fold) is about a quarter here (1.6 -> 1.2%).
- Two more fits (phone regions alone; `--lam .01`) are the same within the noise.

## The reports of 27 Dec, both models, and the gap between the phone and the PC (27 Dec 2026, evening)
Eight more reports (14 on that day, 12 with a picture). All 65 false-cover reports with a picture, the app's rule with both views on the saved picture (`ml/out/auto/v12/both_reports.py`), covered at level 2:

| | f31g strict / balanced / relaxed | f31v9h |
|---|---|---|
| 55 older reports | 18 / 12 / 6 | 14 / **5** / 2 |
| 10 of 27 Dec (f31g's own errors) | 8 / 4 / 2 | 8 / 3 / 2 |

- **Four of the seven new false covers are drawings, taken for nudity** (nude .24, .27, .39, .64 on the phone); on the one cartoon with a picture the teachers say .02. The phone model does not copy its teachers on drawings, so drawings judged by the teachers are a pack for the next training: no labels needed.
- By the user's own words, all 98 false-cover reports: modest women 42, no person 16, dressed men 14, drawings 13, other 13.
- New miss: a woman in a swimsuit under water, small in the picture. Teachers strong .98, f31g .16 / .39 in the two views with woman .23: not covered at balanced by either model.
- **The phone covered all ten, the same model on the saved picture covers four.** Shrinking is not the reason (`ml/shrink_test.py`, `ml/out/auto/v12/gap.py`): one bilinear step against halving steps (commit 4613cf1) moves strong by .09 log-odds in the middle, .37 at the 90th percentile
  and 1.3 at most over 85 big regions of real screens, and changes no count (396 regions, balanced: found 47 and needless 2 with both; the same after cutting a few pixels to the side). The halving is right and costs nothing, but it is no cure. More likely the photo was judged while it was cut
  or on another frame and the answer was kept; the other half of 4613cf1 (a slice's answer is not reused for the whole photo) is about that. Not proven: no picture of the moment of judging is kept in a report. And reports are picked by a high answer, so a second look is lower on average anyway.

## An outside look at the level definitions, guide v9 (27 Dec 2026, an Opus agent, read only)
- **`to_v9` did not reach the teachers' older rows, checked here:** 3,445 of their 5,696 level-2 rows have a zone that nobody answered, 2,984 of these without swimwear or breast on record (970 are Fashionpedia rows with nothing but "upper thigh"), and kept the old label. They would have gone on teaching "one zone = level 2".
  Fixed in `levels.strong_v9` and `kaggle_ft14/run.py`: what is recorded decides when the open zones cannot change it, otherwise unknown.
- Its numbers (f31v9h on the phone regions of locked v12, thresholds picked on the same rows; not checked again here): at 92% found, 145 of 441 level-3-only regions are covered at level 2 against 29 of 2,245 truly needless ones, ~93 of the 145 tank tops.
  So most of what a level-2 user sees covered beyond the definition is level-3 clothing: teaching, not wording. "2+ zones" counted by the app from the zone outputs is no better than the one output (needless 1.29% both, one zone alone 33 against 38 of 51).
- Hard for a small model: knee edge (AUC .82 -> .85 with 1,200 labels), low neckline against cleavage, a small person's swimsuit. Its proposals for the user: no cover for a bare knee alone, a higher bar for a low neckline, a partly bare buttock to level 2, modest swimwear and a worn towel by zones.

## f34: teachers under guide v9, drawings, each view used 3 times instead of 9 (28 Dec 2026, locked v12)
Two full trainings side by side on a rented 2 x RTX 4090 (VAST, $7.8 with all mistakes): 30,000 steps from f32's final weights, 2.8 h each, f32's recipe with new teachers (`ft19*6+lp1v9_raw=40:40,ft20=30:30,lp2v9=30:30`), 120,912 drawings (6% of the views) and
real phone regions 20% (**f34a**) or 7% (**f34b**) of the views. **f34m** = the mean of the two final weights. Last layer fitted on our labels as always (`ml/judge_student.sh`), files in `ml/out/f34/`.

**The teachers.** ft19 = three epochs on from the mean of ft8, ft10, ft12, 3 x ft17; ft20 = on from ft15 (320 px). On phone regions of DEV (118 exposed, 623 needless) the new committee is not better than the old one: level 2 needless 2.1 against 1.1% (+1.0, -1.3 to +3.8). It did learn the definition: on DEV rows that v9
moved to level 3 the median of `strong` falls .92 -> .57 (over .5: 86 -> 67%; 22 and 12 rows), on exposed ones it stays .99.

**Its own exam** (KL to the new teachers on pictures nobody trained on, start -> f34a / f34b): phone 56.4 -> 49.0 / 49.5, public 43.7 -> 36.1 / 33.5, social 34.7 -> 23.8 / 23.7, drawings 21.9 -> 13.5 / 11.9. In f32 the phone number had not moved (49.3 -> 48). Still falling at the end.

| locked v12, five folds: found / needless | f31v9h (0.6.5) | f34a | f34b | **f34m** |
|---|---|---|---|---|
| balanced, level 1 (of all that is not nude) | 97.6 / 3.3 | 97.7 / 3.2 | 97.8 / 3.3 | 97.8 / **2.9** |
| balanced, level 2, phone | 91.9 / 1.2 | 91.9 / 1.1 | 91.7 / 1.2 | 91.9 / **.9** |
| balanced, level 3, phone (modest women) | 89.0 / 5.3 (16.7) | 86.8 / 3.8 (11.8) | 86.8 / 3.6 (11.0) | 86.5 / 3.7 (12.2) |
| strict, level 2 | 96.6 / 3.9 | 96.6 / 4.2 | 96.1 / 3.9 | 96.8 / 3.9 |
| strict, level 3 (modest women) | 95.1 / 10.9 (34.5) | 94.6 / 9.5 (31.8) | 94.4 / 8.7 (28.2) | 94.4 / 8.7 (29.2) |
| 65 false-cover reports covered, balanced, level 2 / 3 | 8 / 27 | 9 / 23 | 6 / 20 | 7 / 21 |
| the same, strict | 22 / 38 | 20 / 29 | 19 / 31 | 18 / 28 |
| 2 missed ones, found at level 2, balanced | 1 | 1 | **2** | **2** |
| the user's 118 screens: of the teachers' 52 (old guide) / needless | 44 / 1 | 41 / 1 | 41 / 1 | 42 / 1 |

- At equal found, against f31v9h, paired: every difference of f34m is inside the noise, but nearly all point down. Level 1 at 97%: -.72 (-1.56 to +.10); level 2 at 92%: -.30 (-.83 to +.25), at 96.6%: +.08; level 3 at 88%: -.41 (-1.80 to +1.03), at 94.4%: -2.08 (-5.73 to +.36). f34b the same (-.47, -.35, -.21, -.57, -2.11).
- **Part of the gain at level 3 is the threshold** (2.5 points less found). The reports are errors of f30g and f31g, so a new model looks better on them than it is.
- Fewer repeats of real phone regions (f34b) are no worse on phone pictures and better on public ones and drawings: keep `phone_share` .07.
- The woman under water that both older models missed (27 Dec) is found by f34b and f34m. Of the drawings reported on 27 Dec the one that f31v9h still covered is free.
- One bare zone alone: median of `strong` on the 67 moved rows .19 (f31v9h) -> .18 (f34m). The refitted last layer had done that part already.
- Drawings: 1,268 of 121,777 were covered at level 2 by f31v9h and not by the teachers (of 32 looked at, all wrong covers: animals, hands, noses, an ear); they were drawn four times as often.
- **App screens (`ml/app_eval.py`, 135,677 regions, one view; f31v9h -> f34m), a quarter fewer needless covers at level 2 and no less found:** balanced level 2: exposed 293 -> 290, needless (modest women, men, drawings, nobody) 96 -> 73, of these drawings 42 -> 25 and modest women 20 -> 12, no person 30 -> 32; not labeled 123 -> 98.
  Balanced level 3: exposed 314 -> 310, needless 227 -> 183. Balanced level 1: needless 37 -> 26. Features: `ml/out/app_feats_f34m`, `app_feats_f34b` (f34b is the same within a few covers).
- **Strict level 2 was worse there** (needless 202 -> 258, modest women 58 -> 103): a handful of hard positives had pulled the threshold of `strong` down to .0088. Set to **.02** by hand: needless 197, exposed 314 against 310; on locked v12 (regions over 302 px, threshold and numbers on the same rows) found 96.2 against 96.9% (4 of 572), needless 3.6 against 3.9%.
  So at strict level 2 the new model is a draw. The strict rows of the table above are with .0088.

## Where f34m still covers modest women, and why (28 Dec 2026, locked v12; `ml/phone_errors.py`, `ml/held_errors.py`, `ml/cut_probe.py`, `ml/cut_compare.py`)
Level 3, women of the phone regions (692 modest, 520 of level 3), casual or reveal whichever is higher; f34m with its fitted last layer, the teachers of f34 as the mean of their logits. Modest women covered at the same share found:

| found | f34m | its teachers | 95% interval of the difference |
|---|---|---|---|
| 80% | 8.5% | 5.1% | +0.0 to +8.2 |
| 88% | **23.1%** | **11.7%** | +3.7 to +18.8 |
| 95% | 47.5% | 34.1% | +1.7 to +24.0 |

- **So up to a factor of two is left to learn from the teachers** (dev alone 23.9 / 10.0%, test 20.8 / 13.2%).
- With the app's thresholds (balanced) f34m covers 67 of the 692. In only 4 of them the teachers are sure (< .15); in 38 they are under .5. These are close calls for the teachers too.
- Haiku described the 67 without knowing the model's answer (with 33 controls mixed in): a short sleeve in only 8, the woman cut by the edge in 43, small in 36 (controls that are left open: 8 and 6 of 16), clothes not visible in half. One vote each.
- **But size and cuts are not the cause:** the distance from the teachers is the same for every size of region (39-56), and on 1,100 cuts of exposed women (57). Cuts of modest pictures with a firm "no", added to the fit of the last layer: 24.4 -> 22.5% at 88% found (-3.1 to +1.0), inside the noise. This says nothing about a full training.
- **Nor is it the phone:** on the 2,082 held-out social pictures f34m covers 410 at level 3 and the teachers disagree (< .5) with only 25; at the same sureness of the teachers the mean logit gap is about 1.0 on phone regions and 0.8-1.0 on the social ones (there only the covered ones were scored, so this is weaker evidence).
  What differs is how many close calls there are. So the gap is borderline clothing anywhere, and web pictures of it are useful: `ml/kaggle_women` collects them.

## The teachers' 12% at level 3: about half of it is wrong labels of the test (28 Dec 2026, locked v12, `ml/teacher_errors.py`)
At 88% of level 3 found the teachers cover 81 of 692 modest women and miss 63 of 520. These 144, mixed with 56 pictures where label and teachers agree, went blind to five Haiku agents (one vote each, `ml/out/f36/teach`);
the 71 disputed answers and 5 agreed ones were then decided by the main session on shuffled contact sheets without their group.
- **Haiku's "yes" is good, its "no" is not:** on the agreed pictures it found 17 of 28 exposed ones and never called a modest one exposed. It misses sweetheart and square necklines, open jackets, a shoulder at the edge (now in `ml/label_task.md`).
- **Of the 63 "missed", 25 are not level 3 at all** (short sleeves, closed clothes, no woman; 19 of them are old labels of the web sets), 12 undecided, the rest real. **Of the 81 "covered", at least 9 do show skin.**
- Modest women covered at 88% found (95% interval):

| labels | teachers | f34m |
|---|---|---|
| v12 | 11.7% (7.7-16.0) | 23.1% (15.0-31.9) |
| decided ones fixed | 5.8% (3.9-9.0) | 15.8% (9.9-22.1) |
| undecided ones left out too | 4.8% (3.1-6.6) | 13.6% (8.5-19.1) |

- **Read the lower rows as the good end:** only pictures where the teachers disagree with the label were looked at again, and that can only help them. Of the 28 agreed level-3 pictures 1 was wrong too; about 16 such labels in the whole set would add some two points.
- So the teachers' real error is nearer 5-8%, and the phone model is two to three times worse than they are: the training with new pictures (f36) has more to give than better teachers.
- The locked test is still v12: a v13 with these 34 fixes is open, and `yt_beach_vlog_11_0.jpg` (maybe a minor) has to leave it.

## Labels of 800 close calls do not improve a teacher (29 Dec 2026, `ml/probe_teacher.py --more`, `ml/women_pick.py`)
Antigravity's second round (300 of the 800: its 251 "yes" and 49 "no"): controls 14 of 14 exposed found, 13 of 14 modest kept; against the main session's 48 blind answers all 10 exposed found, 2 of 24 modest called exposed. It took back 77 of the 247 "yes" of round one that it kept, and 7 of 49 "no".
Linear teacher on SigLIP base, fitted again with the new rows (weight 3); modest women of the locked test covered at 88% of level 3 found, test labels corrected as in "The teachers' 12%" (706 modest, dev and test together):

| labels added | covered | 95% interval of the change |
|---|---|---|
| none | 15.6% | |
| only "no" | 16.6% | -2.8 to +2.5 |
| all of round one | 16.3% | -2.3 to +3.0 |
| the 705 rows where both rounds agree | 15.4% | -2.3 to +2.6 |

**All noise.** 705 rows beside ~66,000 change nothing that can be measured here; only the linear teacher was tried, not a fine-tuned one. No more labels of this kind: f36 learns the new pictures from the teachers' answers.

## Level 2 of f34m: where it still misses and covers too much (29 Dec 2026, locked v12, from the saved features, before f36)
Balanced thresholds, both views as the mean of their logits, same rows as the thresholds were fitted on (the official five-fold numbers are in "f34"). No small-picture rule. No pictures were opened.
- Found 678 of 744 level-2 phone regions; needless 29 of 3,278 (14 men, 9 modest women, 6 without a person).
- **The misses are not swimwear.** By search: swimwear, lingerie, beach, pool 10 of 243 missed; gym, crop tops, leggings 3 of 133; weddings and bridal 10 of 20; the sets `feed` and `phone` 37 of 213; the rest 6 of 135. Strict misses 32 of 744. 35 of the 66 have `strong` < .03; whether their labels are right was not checked.
- **Level-3 clothing covered at level 2: 147 of 520** (137 of 428 bare shoulders). By guide v9 these are too much for a level-2 user.
- Against the teachers: 2.9% needless at 97% found on 113 exposed / 615 needless DEV regions; the v9 teachers had 2.1% on nearly the same rows (118 / 623, "f34"; its share found is not written there), so not a paired comparison. The v9 teachers' answers on the level-2 rows of the whole locked test were not measured.

**What fewer covers at level 2 would cost without a training** (same rows and features; thresholds read off the rows they are judged on):

| `t_strong` | found of 744 | needless of 3,278 | level-3 clothing covered, of 520 |
|---|---|---|---|
| .098 (now) | 678 | 29 | 147 |
| .13 | 664 | 26 | 131 |
| .20 | 650 | 23 | 107 |
| .30 | 635 | 20 | 85 |

- A higher bar frees mostly level-3 clothing and pays about two misses for three of them: not worth it as a default (the relaxed setting is .287 already).
- A higher nudity bar for men alone (.30 where man >= .5 and woman < .3): 3 of the 14 men are freed, 3 more of 695 nude pictures are missed. No.
- `strong` fitted from all 15 outputs (logistic, five folds by search): level-3 clothing covered at 91% found 143 -> 122 of 520 (-4.4 points, 95% interval -8.5 to 0.0), needless unchanged. Free, needs no change in the app, but at the edge of the noise: try it again on the next model's outputs, not alone.
- The usual "needless" number leaves out level-3 clothing. Counted as a level-2 user sees it, 176 of 3,798 (4.6%) are covered for nothing, not 0.9%.

## f36: 126,824 new pictures of borderline clothing, level 2 first: a draw with f34m (30 Dec 2026, locked v12)
Two runs of 30,000 steps from f34m on one rented RTX 4090 ($2.91, 6.3 h, no step skipped, each seed's distance on new views .110 -> .073), the mean of their weights = f36 (`ml/out/improve/f36` on the PC). A fifth of the views were new women pictures, of these 43% at the border of levels 2 and 3 (drawn six times as often).

| f34m -> f36, change with its 95% interval | found | needless |
|---|---|---|
| balanced, level 1 | 98.1 -> 98.1 (-0.6 to +0.6) | 2.8 -> 2.7 (-0.3 to +0.2) |
| balanced, level 2 | 91.9 -> 92.1 (-1.2 to +1.5) | 0.8 -> 0.8 (-0.3 to +0.2) |
| balanced, level 3 | 88.2 -> 88.2 (-2.0 to +2.0) | 3.7 -> 3.8 (-0.4 to +0.6) |
| strict, level 1 / 2 / 3 | +0.0 / +0.5 / -0.2, all noise | +0.0 / +0.2 / -0.1, all noise |

- **As a level-2 user sees it (`ml/l2_compare.py`, level-3 clothing counted), balanced:** covered for nothing 176 -> 159 of 3,798 (29 -> 25 needless, 147 -> 134 of 520 with level-3 clothing), found 678 -> 674 of 744. At equal found (91%) the change of the sum is -0.3 points (-1.1 to +0.6). Noise.
- Real use and reports: the user's screens 1 needless at level 2 as before; reports still covered at level 2 balanced 9 -> 7 of 78, strict 20 -> 22.
- Not in the app. More pictures of the same kind with the same teachers is not the lever.

## Why level-3 clothing is covered at level 2: the teachers' `strong` output does it too (30 Dec 2026)
The three teachers of f34m (.4/.3/.3) on the public rows of locked v12: 699 of level 2, 424 with level-3 clothing, 733 modest women, men and nude negatives. The 644 private rows and the rows without a person are not in it, so do not compare with the 520 / 3,278 above.
- Of the 131 level-3 rows that f34m covers (its bar .098), the teachers are sure of level 2 (`strong` >= .5) in 96 and doubt (.15-.5) in 26. Only in 9 they say no. f34m copies them.
- **The teachers are wrong there, mostly not the test.** One blind look by Claude (one vote, controls mixed in) at the 121 level-3 rows with teachers' `strong` >= .5: 93 are not level 2, 7 are, 21 unclear. Controls: 18 of 20 agreed level-2 rows were called level 2, none of 20 agreed level-3 rows (3 unclear). Typical: a bare belly alone, one bare thigh, a tank top, an open back, a swimsuit held in the hands.
- **The same teachers' zone outputs know better.** Level 2 put together from their zones by guide v9 = the highest of swimwear, breast skin, and the second highest of {belly, upper thigh, shoulder or neckline}; nudity as before:

| level-3 clothing covered at equal found, of 424 | 88% | 91% | 95% |
|---|---|---|---|
| teachers, `strong` (what f34m and f36 learned) | 68 | 98 | 145 |
| teachers, from the zones | 47 | 68 | 117 |
| f34m, `strong` (what the app uses) | 88 | 118 | 194 |
| f34m, from the zones | 71 | 99 | 168 |

- Teachers, zones against `strong` at 91%: -6.7 points (95% interval -11.2 to -2.1), needless unchanged (-0.6 to +0.9). The rule comes from the guide and was not tuned, but it was one of three ways looked at on the test set itself.
- f34m on the whole locked v12 (both views): zones against `strong` at 91%: level-3 clothing 144 -> 128 of 520 (-7.6 to +1.3 points, noise), but needless 29 -> 41 of 3,278 (+0.03 to +0.8 points, worse). **So no swap in the app.** The idea is a training with the teachers' zones as the target of `strong`; that the student gains from it is not shown yet.

## 758 close calls labeled under guide v10 by Haiku (30 Dec 2026, `ml/gemini_v10.py`)
Instead of Antigravity (user, 30 Dec). 14 Haiku 5.5 agents, ~57 pictures each, one picture per call, amounts asked (belly strip/half/most, thigh part/to_hip, chest low/clear), the level derived. 797 lines with 19 hidden controls and 20 repeats.
- **Controls:** the level right in 19 of 19; one bikini belly called "half" instead of "most". **Repeats:** 14 answered twice, same level 14 of 14; same belly 12, thigh 11, chest 11.
- **First part, blind against the main session:** 38 of 42 clear pictures the same level. The instructions were sharpened after it (bra tops, sheer over briefs, cut limbs are no reason to skip).
- **Then the main session looked at every answered picture** on contact sheets with Haiku's answer shown (not blind) and changed 33: 19 of 153 level 2 pictures were missed (12%), 10 were called level 2 wrongly. Misses: pregnant or dancer bellies, bra tops, very short garments, two clefts.
- **The user's marks in the batch:** 30 of 36 clear ones the same level; four of the six others are ordinary shorts or a mini skirt he had marked "cover" and guide v10 leaves at level 3.
- **Result:** 637 usable rows, 153 level 2: 85 clear chest, 33 thigh to the hip, 20 most of the belly, 27 swimwear or bra top (they overlap). 82 skipped (age not certain), 39 without a usable woman. File: `labels_v10.jsonl` in the project folder `level-border/` and in `ml/out/gemini_v10_key/`.
- Few positives for belly and thigh: a teacher answer fitted on these alone will be weak; swimwear rows can add clear positives.

## A "small child" output on f34m's own features: babies' faces are there, but faces alone do not carry over (30 Dec 2026, `ml/small_child`)
Users complain that babies and small children are covered. Every picture that may show a minor is out of the training, so the model never learned that children are not to be covered (its `woman` is >= .9 on 57% of FairFace faces aged 0-2). Likely the cause; no reported picture was opened.
A small head on the frozen features of f34m, learned from 10,500 FairFace faces (faces only, CC BY 4.0), each filling the region and pasted small. Tested on 3,490 other faces and on whole pictures of grown, dressed women; score >= .9:

| learned from | 0-2 found, full / small | 3-9 | 10-19 called small child | 20+ | whole pictures of women called small child |
|---|---|---|---|---|---|
| faces only | 76 / 61% | 32 / 22% | 5 / 3% | 1.1 / 0.7% | **24.9% of 225** |
| faces and 224 of the women as "not a child" | 79 / 62% | 36 / 23% | 6 / 4% | 0.9 / 0.4% | 1.3% of 225 |

- **Not usable as it is.** The second row may only have learned "a face alone or a whole picture", since all its children are faces. Whether it finds a child in a whole picture is not known.
- The features do hold the age of babies, so an extra output (almost no added time) is worth fitting again once whole pictures of fully clothed children may be used. Ages 3-9 are weak on frozen features and probably need the full training.
- Children in diapers cannot be measured: such pictures are never collected. The check there is the users' complaints, by scores only.
- A separate face-and-age model before each cover was built as a trial and dropped (user: it would delay the cover).

## The small-child output, learned from dressed children: 16th output of f34m (30 Dec 2026, `ml/small_child/run.sh`)
Pictures of Open Images by human labels alone (`select_oi.py`; list in the project files, `small-child/sel.json`): 2,974 of a baby, toddler or child with a verified full garment and no grown person, 6,767 of grown people (2,267 with swimwear, underwear or bare skin labels), 1,300 of a child beside
a grown person (= "no"). Read into memory only, features kept, nobody saw them; 718 pictures of children for which f34m had the slightest doubt about the clothes were dropped, 271 could not be read. **No picture of a child who is not fully dressed is used anywhere.** Plus the FairFace faces above. Every picture also cut, and with all below the head painted over.
- **A plain head only learns "dressed".** It found 64% of the dressed children (at .7), but 1% once their features were moved by the difference between covered and uncovered grown people. With those directions taken out of the features first: 64% and 64-65%, at no cost on adults.
- Shipped head (64 hidden, five folds by picture):

| score | dressed children found | features shifted | head only | grown people the app covers at level 2, let go | child beside an adult |
|---|---|---|---|---|---|
| .7 | 59% | 60% | 57% | 0 of 785 | 6.8% |
| **.8 (app)** | 49% | 51% | 47% | **0 of 785** (95%: under 0.5%) | 3.6% |
| .9 | 35% | 37% | 30% | 0 of 785 | 1.7% |

- **The locked test v12 (never trained on): no right cover is lost** at .7, .8 or .9, 0 of 679 nude and 0 of 903 of level 2.
- The first fit, without the phone and hard training pictures as "not a child", let 4 of these 903 go, and 27 grown people in massage pictures of the phone set (lying down, eyes closed). With them (26,267, features only): 9 of 26,267 pass at .8, out of fold, and the children found stay the same.
- On faces alone at .8 (filling the region / small): ages 0-2 79 / 68%, 3-9 37 / 30%, 10-19 7 / 6%, 20+ 1.0 / 1.3%. So babies are found best, and a few teenagers will not be covered; that is why the app does not use .7 (14 / 15% of 10-19).
- **In the app on the Redmi 13 (30 Dec 2026, spike, level 2, balanced; `infer_ms` of scans with photos, median / p90): no slowdown.** YouTube 310 scans
  45 / 117 ms (before: 740 scans, 53.5 / 144), Facebook 298 scans 58 / 146 (before: 4,775 scans, 63 / 145). About two minutes of scrolling per app, so the small gain may be chance.
- **What is not known:** how many children in diapers it finds. That is never measured with pictures; the shift is a stand-in. Users' complaints, by scores (`child` is in the scan log), are the real check.
- The file: outputs 1-15 as before (largest change 1e-6 on 125 pictures), 3,528 -> 3,784 KB, 9.5 ms before and after (PC, one thread). Not yet timed on the phone. sha256 `f7cc7e798775`.
- Another main model has other features: run `run.sh` again. It gives .8 only as a start: read the table it prints.

## Guide v10: the teachers can tell a strip from a bare belly, once asked (30 Dec 2026)
Two new answers, "most of the belly bare" and "thigh to the hip", fitted as a last layer on the frozen features of the three v9 teachers. Labels: 509 of the 637 usable pictures of the batch above (the others, mostly limb crops, are not in R2) + 420 women pictures of the f36 packs labeled by Claude on contact sheets (one look, picked where f34m is sure of belly or thigh). Five folds by source, three seeds.

| level-3 pictures covered when 90% of the very bare ones are found | teachers' v9 zone | teachers' `strong` | new answer |
|---|---|---|---|
| belly (49 very bare, 518 a strip or a wrong zone answer) | 28% | 66% | **8-13%** |
| thigh (77 to the hip, 638 ordinary shorts, skirts, slits) | 34% | 45% | **23-30%** |

- "Half" bellies (level 3 by v10) are still covered in 48-59% (zone answer: 83%). The range is over five strengths of the fit, not chosen on other data.
- On the Haiku pictures alone (14 bellies, 27 thighs) the belly answer is no better than the zone (20-29% against 25%) and the thigh a little (33-37% against 40%): most of the gain is seen on the fashion pictures. A better answer needs more labels like those of phones and feeds.
- Good enough to be the target of `strong` in the next run; the heads are in `f36/teacher_heads_v10.npz` in the project folder. Whether the student gains is not known.

## Ten reports of 30 Dec (app 0.6.6 / 0.6.7, f34m; numbers only, no pictures opened)
- 8 false covers at level 2, 2 misses. **Four of the eight come from the suspicion of nudity, not from clothes** (`nude` .28-.82 against the bar .18, `strong` under .03 in three; a man twice, a drawing, nothing): guide v10 does not touch these. The four others are women with `strong` .18-.52 (three marked modest): the case v10 is for, not checked on the pictures.
- The two misses have `strong` .02 and .12 with man .97 and .66: the first is far from any bar; the second is over the bar of `strong` (.098) and was still not covered, so look at the app side (small picture rule, or not judged on the same cut).
- A higher nudity bar where no woman is seen does not pay: .30 instead of .18 frees 4 of 29 needless and misses 3 more of 695 nude pictures (locked v12).
- So the next run also needs men, drawings and pictures without a person where f34m suspects nudity.

## Locked test v13 (guide v10) and f34m on it: the bar of level 2 can go up (30 Dec 2026)
v13 = v12 with levels 2 and 3 looked at again under guide v10 (`ml/locked_test.py`, one look, by Claude). Level 2 went from 744 to 515 phone regions (133 rows down to level 3, 153 set aside as too unclear or PC-only), level-3 clothing from 520 to 616.
f34m, balanced, both views, `t_strong` moved and everything else as in the app; change against .098 with its 95% interval (bootstrap by search):

| `t_strong` | found of 515 | level-3 clothing covered, of 616 | needless of 3,278 |
|---|---|---|---|
| .098 (app 0.6.7) | 501 | 228 | 29 |
| **.17** | 499 (-1.1 to 0.0 points) | 190 (-8.2 to -4.1) | 23 (-0.4 to -0.1) |
| .20 | 496 (-1.9 to -0.3) | 183 (-9.5 to -5.2) | 23 |
| .287 (relaxed) | 487 (-4.6 to -1.3) | 166 (-12.8 to -7.9) | 20 |

- **.17 for the balanced setting:** a sixth fewer level-3 clothing and a fifth fewer needless covers for 2 of 515 level-2 pictures; nude pictures 688 instead of 689 of 695. Picked on the same rows it is judged on, so a little too kind. Of today's four reports of women it would free none for certain (`strong` .175, .37, .43, .52).
- The old bar was set by v9 labels that called two half-bare zones level 2; those rows had the low scores.
- It is a small gain: 190 of 616 are still covered. The training is for them.

## f34n: the last layer alone learns the border of guide v10 (30 Dec 2026, free, not in the app yet)
Only the row of `strong` in f34m's last layer is fitted again (`ml/refit_strong.py`); features and the other 14 outputs are the same numbers. Target: the highest of the teachers' swimwear, breast skin, "most of the belly" and "thigh to the hip", on 6,000 women pictures of the f36 packs, held down by 14,106 rows on which f34m says a clear no.
Locked v13, app rule, both views, bars set to find as many level-2 pictures as f34m does with the bars of PR 7:

| setting (`t_strong`) | found of 515 | level-3 clothing covered, of 616 | needless of 3,278 | nude of 695 |
|---|---|---|---|---|
| strict: f34m .02, f34n .11 | 508, 508 | 371 -> 339 | 96 -> 83 | 693, 693 |
| balanced: f34m .17, f34n .30 | 499, 499 | 190 -> **162** | 23, 23 | 688, 689 |
| relaxed: f34m .287, f34n .44 | 487, 487 | 161 -> **102** | 15 -> 14 | 684, 684 |

- With the bar set inside every bootstrap draw: at 95% found level-3 clothing -13.0 to -3.9 points, at 97% -15.4 to +3.4 (not certain there). The three bars are picked on the rows they are judged on.
- What level 3 covers does not change (level-2 and level-3 rows found, needless, nudity): `reveal` covers them there.
- 976, 2,400 and 6,000 pictures give nearly the same, and so does a fit on all 1,920 features (worse on the test): the features are the limit now, so more needs a training (`train_long.py --strong-heads`).
- The same fit with the teachers' old `strong` as the target gains nothing: it is the new border, not more data.
- **On the user's own screens and reports (`ml/real_use.py --app`, judged by teachers of guide v9) it is a draw:** level-2 covers of 396 regions, f34m with PR 7's bars -> f34n: strict 54 -> 50, balanced 39 -> 41, relaxed 38 -> 38; of 78 reports 20 -> 17, 6 -> 7, 3 -> 5. Too few to prefer either; not proposed for the app before f37 is judged.
- Not checked: `t_strong_small` (.6), which was left as it is although the scores moved.
- TFLite made in the cloud with the PC's versions (onnx2tf 1.28.8, tensorflow 2.19.1): at most .0036 from torch. Two files in the project folder, `f34v10/modesty_320.tflite` (15 outputs) and `f34v10/with-child/modesty_320.tflite` (with the small-child output of PR 6, whose features are the same, so it needs no new fit).

## f37n: a training with `strong` by guide v10 beats the model in the app (30 Dec 2026, not in the app yet)
f37 = f36's pictures and recipe, one run of 30,000 steps on from f34m, `strong` = the highest of the teachers' swimwear, breast skin, "most of the belly", "thigh to the hip" (`--strong-heads`). VAST, $1.64. f37m = the mean of the weights of f34m and f37. **f37n** = f37m with its last layer fitted for level 3 on our labels (`refit_head.py`, GUIDE=v9) and for `strong` (`refit_strong.py`).
Level-3 clothing covered at level 2 / needless, locked v13, when the same share of the 515 level-2 pictures is found:

| found | f34m (app) | f34n (no training) | f37 raw | f37m refitted (f37n) |
|---|---|---|---|---|
| 88% | 89 / 14 | 45 / 14 | 42 / 17 | **44 / 15** |
| 91% | 132 / 16 | 74 / 16 | 56 / 20 | **53 / 16** |
| 95% | 167 / 20 | 115 / 19 | 97 / 24 | **102 / 22** |
| 97% | 206 / 25 | 164 / 24 | 129 / 30 | **129 / 23** |

- f37n against f34m: level-3 clothing -14.3 to -7.0 points at 95% found (certain at 88-95%, not at 97%: -20 to +1). Against f34n it is better at every point but inside the noise.
- The run alone (f37) has more needless covers; the mean with f34m takes them away again. The mean without a refit gains nothing.
- App rule with bars that find as much as the app does now (`t_strong` strict .20, balanced .43, relaxed .53):

| setting | found of 515 | level-3 clothing of 616 | needless of 3,278 | nude of 695 |
|---|---|---|---|---|
| strict | 508 -> 508 | 371 -> **269** | 96 -> 74 | 693 -> 693 |
| balanced | 499 -> 500 | 190 -> **134** | 23 -> 24 | 688 -> 690 |
| relaxed | 487 -> 490 | 161 -> **99** | 15 -> 18 | 684 -> 686 |

- Level 1 with the bars unchanged: nude 682 -> 681 of 695, needless 149 -> 154 of 5,045 (a draw). Level 3 at the same recall: needless 100 -> 98 balanced, 262 -> 240 strict, 60 -> 69 relaxed.
- The bars, and the choice of the mean, were made on the rows they are judged on: a little too kind.
- Its features are new, so the small-child output has to be fitted again on it (done: `f37/final/with-child/`, the file of PR 8).
- On v14 (ten rows less) the same: balanced 499 -> 500 of 514 found, level-3 clothing 190 -> 134 of 613, needless 22 -> 23 of 3,274, nude 688 -> 690 of 695.
- **The user's own screens and reports (`real_use.py`, judged by v9 teachers), level-2 covers f34m -> f37n:** 396 regions: strict 54 -> 51, balanced 39 -> 39, relaxed 38 -> 37; 78 reports: 20 -> 15, 6 -> 6, 3 -> 5. A draw.
- **20,000 random regions of app screens (packs of the training, so both models saw most of them; one view), level-2 covers:** strict 131 -> 120, balanced 78 -> 79, relaxed 63 -> 61. A draw: no new covers of drawings and icons.
- So the gain is on women in level-3 clothing, which these two sets hardly have.

## The small-child output does not see children in diapers; the face alone would help part of the way (31 Dec 2026)
The output fitted again on f37n is as good as on f34m (dressed children 48%, 0 right covers of locked v13 lost at .8). Then the user reported six covered pictures of children in diapers (Google app, level 2).
Read from the phone's scan log, numbers only, no picture opened: child score **.002, .003, .000, .000, .012** and .57, with nudity .92, .81, .50, .35, .85 and .08.
- **A lower bar cannot fix it:** the first five are at zero. The .57 one would pass at .5, but there 35% of the faces of ages 10-19 and 11% of 20-29 pass too. The check with shifted features did not foretell this.
- **The age from the face alone** (BlazeFace finds it, f37n reads the cut; the body is not in it), Open Images, every face in the picture must be a small child, bar .8 / .7: dressed children 33 / 43%
  (face found in 85%); grown people covered at level 2 and let go: 4 / 8 of 338 in the revealing group. FairFace: 0-2 78 / 86%, 3-9 37 / 52%, 10-19 7 / 14%, 20+ 1 / 2%. A layer learned from faces only is not better.
- **As a trial in the app (31 Dec 2026, face2, not in a PR):** the photo is covered first, then the faces are looked for (also turned by 90 degrees); if every face is a small child's (.8, nudity under .9) the next scan takes the cover off.
  Right covers taken off on locked v13 (PC, all rows): **4 of 1,236 at level 2, 1 of 680 nude**; Open Images: 2 of 333 grown people, 33% of dressed children found.
- On the Redmi 13 finding faces takes 130 ms (median, p90 326) on a thread of its own. On the scan worker it held the next scan up by 177-336 ms; now 2-38 ms. infer_ms median / p90, two minutes each: Facebook 75.5 / 155
  (f37n without it 63 / 172), YouTube 58.5 / 143 (45 / 114): perhaps slower, other feed. In 18 checks while scrolling no child came up (highest .29), so a cover coming off was not seen yet.
- **First real use (31 Dec 2026, scan log only, no picture opened):** in an image search in Chrome the check took the cover off 8 photos. Still covered: about 7 with a nudity score of .91-.99 (sure nudity, never asked about faces), 6 without a face or
  with one too small, 2 with a child score of .69 / .79. Which four were reported is not in the log.
- **The user raised the sure nudity limit to .99 when the faces say it** (`FACE_NUDE_SURE`; the whole-photo child output keeps .9). Right covers taken off on locked v13 at child .8: limit .9 **4** of 1,236, .97 4, .99 **4**, no limit 9 (6 of them nude).
  The price: some undressed babies are uncovered too, the model cannot tell them from babies in diapers. Allowing smaller faces (14 px, any share of the photo) would cost 7 instead of 4 at .99: not taken.
- **Second real use (face3):** three reports, nudity .35 / .92 / .90, all under .99: the face check failed on them, not the nudity rule.

### An age model of its own for the faces, asked after the cover (31 Dec 2026, `age_train.py`, trial face4)
MobileNetV4 conv small, 112 px, FairFace only (86,744 faces, CC BY 4.0), 6 epochs on the CPU (35 min), FP16 5.0 MB. It runs on the face thread after the cover is up, so no cover waits for it. The main model's 16th output read faces from frozen features and was weak on 3-9.
| at the same share of grown faces let through (.2% / 1%) | 0-2 | 3-9 | 10-19 |
|---|---|---|---|
| 16th output on the face | 60 / 78% | 17 / 37% | 1 / 7% |
| age model | 98 / 99% | 70 / 90% | 10 / 28% |
- **Bar .85:** 0-2 97% (24 px faces 92%), 3-9 60%, 10-19 5.6%, 20+ .10%. The locked test helped to choose it (.8 took off 5, .9 none), so its number is a little kind.
- **Smaller and fainter faces count now** (18 px instead of 28, 5% of the photo's side instead of 10%, finder score .35 when none is over .5): readable faces on dressed children of Open Images 64 -> 91%.
- Open Images, exact rule at .85: dressed children 47% of 310 (was 33% with the old rule); grown people covered at level 2 and let go 0 of 114. A child beside a grown person 8% of 294 (the grown face was not found).
- **Right covers taken off on locked v13: 2 of 1,236 (1 nude); the old rule 4.**
- With the main model of the app (f34m, 16 outputs) the same: 2 of 1,237 (1 nude).
- On the Redmi 13 (face4): 15 checks in 12 s of quick scrolling through covered pictures, find 73 ms median (p90 164), age 43 ms median when it runs. Facebook without covers: no check at all; infer_ms 57 / 188 over 132 scans.
- **Android 11-13 (display capture):** the capture shows our cover, so a new scan never judges the photo again. There the answer takes the cover off directly (`Freed`, `Overlay.keepOnly`); unit tests only, on no phone yet.
- Stays covered: no face to be seen, a face from behind, older children the model is not sure about, nudity from .99.
- Children in diapers stay out of every set: such pictures are never collected or opened.

## f38: food, things, drawn figures, art and shop photos (1 Jan 2027, Modal L40S, 2.6 h, about $7.5): a draw, not for the app
- **Why:** the three v9 teachers (with `teacher_heads_v10`) were right on 6 of 8 new wrong covers (spoon of chocolate, a drawing, f104, 3b16, 71e9, db69); e531 is on their edge, and 7eef they would cover at level 2 too. So the student alone is wrong there.
- **Data:** `ml/kaggle_things` went through about 200,000 public pictures and kept 21,394 after the child gate; f37n covers 4,290 of these. Real food is almost never covered: 58 of 70,000. Training: f37's recipe from `f37m_raw`, 24,000 steps, these pictures 10% of the views.
- **f38m** = mean of the weights of f38a and f37m, the level-3 rows of the last layer moved over from f37n, `strong` fitted again (calm rows: 8,700 public pictures instead of the PC's lists). Bars for as much found as f37n: .155 / .38 / .485.
- Locked v14, the 5,288 rows whose pictures are in the cloud, f37n -> f38m, level-3 clothes / needless at the same recall: strict 236 / 64 -> 236 / 79, balanced 119 / 21 -> 128 / 25, relaxed 93 / 16 -> 97 / 17. Nudity found 688 -> 687. Level 3 (balanced) 950 -> 950 found, 84 -> 90 needless. f38a alone is a little worse.
- 261 held-out pictures of the new kinds: of 186 that the teachers clearly do not cover f37n covers 10, f38m 3 (measured with f38m's first head, bar .355); of the 63 that they cover both find 54. Small numbers. This did not carry over to the reports:
- **The 8 new wrong covers: 5 stay covered by both** (spoon strong .55 -> .39, bar .38; drawing nude .49 -> .31, bar .18; 71e9 nude .54 -> .37; e531 .50 -> .40; 3b16 .47 -> .48); the other three are covered by neither when both views are averaged. 78 older reports: 5 wrong covers each (one solved, one new).
- **Lesson:** most scores went the right way, but one run with 45 examples of wrongly covered food is too little. More of the model's own mistakes are needed, not more pictures that it already gets right.

### What limits the phone model on these mistakes (1 Jan 2027, all in the cloud)
- **Not its size.** Of 1,005 pictures that f37n covers and f38a was trained on, 868 stay covered with both views, and only 117 of those are clear mistakes (teachers: nudity < .05, strong < .1). f38a still covers 6 of the 117, the average f38m 33. On held-out pictures of the same kinds, f37n covers 10 of 186, f38a 3. So it learns them, and the new pictures held only some 500 to 600 real mistakes; averaging with f37 gives a part back.
- **Not the bar.** From .43 to .53 loses 10 of 514 level-2 pictures, and the spoon (.55-.57) stays covered.
- **Not the way the app shrinks a picture.** 2x2 sampling with halving against the smooth resize of the training: locked test unchanged (balanced 500/119/21 against 498/118/22); single pictures at the bar do flip (f104, db69, 7eef). Measured as the app shrinks, both f37n and f38m cover 7 of the 8 reports, not 5; 78 older reports: 6 wrong covers and 1 miss against 5 and 0.
- **A bigger network asked only when the phone model is unsure** (last resort, the user's condition): the three teachers' clear no on f37n's covers, locked test, balanced: found 500 -> 500, nudity 688 -> 688, needless 21 -> 17. 97 of 140 needless covers and 64 of 1,188 right ones lie within 1.5 log-odds of the bar. Not measured on a phone.

## f39: trained on the phone model's clear mistakes only (1-2 Jan 2027, Modal, about $10 of the $20): better only on its own kind; f37n stays
- **Data:** `ml/kaggle_mistakes`, about 8,700 clear or near mistakes of f37n (the teachers clearly do not cover), 1,316 of them held out. Candidates: f39m (bar of `strong` .37) and f39c_m (.48), balanced level 2; app f37n .43.
- **Held-out mistakes (1,316):** wrong covers f37n 392, chosen blend 211, at about the same nudity found; the best single run 126, with a few more nude pictures missed.
- **Fresh pictures nobody was trained on** (`modesty-mistakes-new0..2`: 258,000 film posters, places, shop photos and parts of them; balanced, both views), f37n / f39m / f39c_m:
  - clear wrong covers 119 / 76 / 33
  - found, of 2,939 that the teachers cover: 2,298 / 2,314 / 1,931
  - nudity found, of 487 that the teachers put at .5 or more: 434 / 414 / 325
  - with the bars moved until both kinds of recall are at least f37n's (fitted on these same pictures, so a little kind to the new ones): 119 / 89 (nudity bar .137, strong .43) / 116
- **So f39c_m's gain is mostly a higher bar**, and f39m's gain on these kinds (they are the kinds it was trained on) is about a quarter.
- **The search through all 858,307 pictures of our packs** (`ml/kaggle_score`, free T4, 407 min; clear = teachers' nudity < .05 and strong < .1; balanced, both views): wrong covers outside the lists f39 was trained on: f37n 941, f39m 1,115, f39c_m 864. Of 9,512 pictures of clear nudity uncovered: 349 / 302 / 345. So f39m learned its examples and did not become better elsewhere.
- **No further run:** the search brings about 1,100 new wrong covers and 300 missed nude pictures out of 858,000, too few, and the locked test and the reports (section "Modal runs f38 and f39") say the same: f37n stays. About $10 of the $20 is unspent.
- `scores.npz` of that job (version 1) holds the teachers as woman, nude, revealing, strong; the phone models as woman, revealing, nude, strong. `template.py` is corrected since.
- **Reports:** of the 6 recent pictures that should not be covered f37n covers 5 and the new one 4; older reports 6 errors against 5.

## Modal runs f38 and f39 (`f38m`, `f39m`, `f39c_m`) vs `f37n` (2 Jan 2027, locked v14, real_use, 95 Supabase reports)
Four runs on Modal (NVIDIA L40S, ~$11.5 of January's $30 credit; `f39b` left an empty dir with no log):
- `f38a` (24k steps, 155 min, init `f37m_raw`, lr `2e-3`, added `/things/` 10%, `/women/` 20%, `/social/` 17%, `/draw/` 6%, `teacher_heads_v10`): strong teacher-exam drop across the board (`phone` KL 49.3 -> 45.0, strong 7.43 -> 4.89%; `look` strong 3.60 -> 1.93%; `socheld` 2.43 -> 1.07%; `drawheld1` 27.0 -> 18.2; `thingsheld2` strong 19.32 -> 15.03%), and `phone` KL was still falling at step 24,000.
- `f39p` (4k steps, 35 min, init `f37m_raw`, lr `7e-4`, `/mistakes/` 4,178 rows at 12% share): `misheld` KL 241.4 -> 94.6, but `phone` flat (49.3 -> 49.4) and `womenheld1` strong regressed (12.08 -> 26.06%).
- `f39a` (12k steps, 83 min, init `f37m_raw`, lr `1e-3`, `/mistakes/` 6,585 rows at 9% share): `misheld` KL bottomed at step 8,400 (87.9) then rose to 98.6 (overfitting ~28x repeats); `phone` KL 49.3 -> 48.2 (weaker than `f38a`).
- `f39c` (12k steps, 82 min, init `f38a_raw`, lr `1e-3`, `/mistakes/` 9% share): `misheld` KL bottomed at step 7,200 (86.9) then rose to 92.2, while erasing `f38a`'s gains (`phone` KL 45.0 -> 49.5, strong 4.89 -> 6.18%; `look` strong 1.93 -> 4.64%; `thingsheld3` 30.0 -> 47.1).

Evaluated on PC: `f38m` (`avg(f37m_raw, f38a_raw)` refitted), `f39m`, `f39c_m` vs `f37n` and `f34m` on `locked_test_v14` (both views, matched recall, paired bootstrap 95% CI vs `f37n`):

| locked v14 (matched recall) | f34m | f37n | f38m | f39m | f39c_m |
|---|---|---|---|---|---|
| L1 needless / 5,147 at 96% nude | 68 (1.32%) | **68 (1.32%)** | 82 (1.59%) | 97 (1.88%) | 113 (2.20%, worse) |
| L1 needless / 5,147 at 98% nude | 141 (2.74%) | 143 (2.78%) | 138 (2.68%) | 139 (2.70%) | 215 (4.18%, **worse** +0.35..+4.77) |
| L1 needless / 5,147 at 99.5% nude | 372 (7.23%) | 426 (8.28%) | 432 (8.39%) | 451 (8.76%) | 595 (11.56%, **worse** +0.89..+27.65) |
| L2 neg / L3-clothes at 91% found | 14 / 131 | **15 / 53** | 15 / 65 | 14 / 57 | 12 / 67 |
| L2 neg / L3-clothes at 95% found | 19 / 166 | 20 / 102 | 22 / 102 | 20 / 100 | 16 / 101 |
| L2 neg / L3-clothes at 97% found | 22 / 188 | **22 / 124** | 27 / 138 | 24 / 163 | 19 / 143 |
| L3 neg / modest women at 88% found | 51 / 36 | 57 / 42 | 49 / 34 | 55 / 40 | 49 / 36 |

Real use (396 regions of 118 screens) and all 95 Supabase collector reports with images (pulled 2 Jan 2027 across all 4 dev installs: 90 FP, 15 since 28 Dec, 7 since 31 Dec; 5 FN), balanced thresholds matched to `f37n`'s v14 recall:

| balanced (v14 matched) | real_use L2 (teacher / nn) | FP / 90 L2 (L3) | FP >= 28 Dec / 15 L2 | FN caught / 5 (L2 / L3) |
|---|---|---|---|---|
| f34m | 43 (42 / 1) | 20 (37) | 12 | 2 / 3 |
| **f37n** | 39 (38 / 1) | 14 (37) | 9 | **3 / 4** |
| f38m | 42 (41 / 1) | 14 (37) | 9 | 2 / 3 |
| f39m | 42 (40 / 2) | 12 (36) | 8 | 2 / 3 |
| f39c_m | 41 (39 / 2) | 11 (37) | 6 | **1 / 2** (strict also 1 / 2!) |

- **Verdict: none of `f38m`, `f39m`, `f39c_m` beats `f37n`; keep `f37n` as the best model.**
- `f38m` and `f39m` are statistical draws with `f37n` on `locked_test_v14` (all L2/L3 CIs cross 0; `f39m` slightly softer at L1 96% `[+0.00, +0.89]`) and both miss 1 more FN report at balanced (`20261230-123617-7756`, `g` drops 0.49 -> 0.30 / 0.24).
- `f39c_m` clearly regresses: statistically significant L1 nudity drop at 96%, 98% and 99.5%, and collapses FN recall to 1/5 even at strict (`20261227-190027-8e53` drops from `g=0.82` to `0.03`).
- Of the 12–14 remaining FP reports at balanced L2, 11 are shared by all four models (3 drawings, 3 modest women, 2 no-person, 2 other, 1 dressed man; 7 of the 11 from Instagram).

## Complementary stress test set `locked_stress_v1` (2 Jan 2027, 1,142 rows across 14 slices)
Built to cover blind spots missing from `locked_test_v14` (`ml/fetch_stress_test.py`, `ml/build_stress_manifest.py`, `ml/stress_eval.py`): 757 new Openverse CC + Flickr public-feed photos (SigLIP child gate `p_child < 0.12`, 153 dropped unviewed, 3 more dropped during visual labeling, 11 near-copies dropped, all visually labeled under guide v10), 155 labeled `test_more` Commons photos (90 nude + 65 hard negatives), 90 simulated phone-screen layouts of the new nudity (`nude_more_screen`), and 140 simulated 55% scroll-edge crops (`cut_scroll_pos` / `cut_scroll_neg`). Protected from training in `ml/locked_test.py:locked_paths_and_hashes()`.

Baseline evaluation (app rule, both views `look_inset=0.12`, balanced thresholds):

| slice (n) | f34m L2 | f37n L2 | finding |
|---|---|---|---|
| `hands_dough` (78 neg) | 0/78 (0.0%) | 0/78 (0.0%) | Hands/dough/baking are solved |
| `skin_food_objects` (88 neg) | 1/88 (1.1%) | 1/88 (1.1%) | Skin-toned food/objects are clean |
| `beach_modest` (86 neg) | 2/86 (2.3%) | 1/86 (1.2%) | Empty beaches / wetsuits are clean |
| `modest_israeli` (69 neg) | 0/69 (0.0%) | 0/69 (0.0%) | Modest/Israeli street clean (5/5 L2 pos caught) |
| `drawings_art` (71 neg) | 3/71 (4.2%) | 4/71 (5.6%) | Oil paintings/portraits still trigger L1/L2 |
| `statues_mannequins` (86 neg) | 7/86 (8.1%) | 7/86 (8.1%) | **Real blind spot**: marble statues & mannequins score `nude` 0.88-0.97 |
| `men_daily` (86 neg) | 17/86 (19.8%) | 11/86 (12.8%) | **Biggest FP blind spot**: beach volleyball / shirtless men mistaken for women |
| `nude_more_clean` (90 nude, L1) | 89/90 (98.9%) | 88/90 (97.8%) | Strong L1 on clean photos (90/90 at L2) |
| `nude_more_screen` (90 nude, L1) | 83/90 (92.2%) | 83/90 (92.2%) | **-5.6 pts L1 drop** when same nudity is inside phone-screen cards |
| `cut_scroll_pos` (60 L2 pos) | 46/60 (76.7%) | 43/60 (71.7%) | **Fast-scroll cut gap**: 55% edge crops lose ~20-25 pts L2 recall |
| Total hard negatives (706) | 35 (4.96%) | **31 (4.39%)** | `f37n` beats `f34m` on untouched data |
| Total L3-only clothes (50) | 24 (48.0%) | **14 (28.0%)** | `f37n` cuts L3-at-L2 covers by 42% at identical L2 recall (113/138, 81.9%) |

### Expanded `locked_stress_v2` (2 Jan 2027, 1,634 rows across 17 slices)
Added: (a) 114 newly labeled `test_more` Commons images (`nude_more_clean`/`screen` now 134 nude/implied, `test_more_neg` 133), (b) 60 real Redmi 13 phone regions of the blind spots (`phone_blindspots`: 29 men in sports/beach, 15 statues/mannequins, 9 modest Israeli fashion, 4 oil portraits), and (c) 138 child-gated (`p_child < 0.05`) non-Wikimedia `markandey14/nsfw_detection_xl` test photos (`nude_hf_clean`/`screen`; 391 more kept in `ml/data/hf_nsfw_xl/train/` for training).
- `phone_blindspots` (59 neg): **10.2% L2 false covers** (6/59) and 6.7% L1 (4/59) for both `f34m` and `f37n` (e.g., classical oil portrait `nude=0.737`), confirming the blind spots on real Redmi 13 screens.
- `nude_more_clean` -> `nude_more_screen` (134 nude/implied, `f37n` balanced): L1 91.8% -> 87.3%, L2 97.0% -> 91.0% (newly added `implied` nudity is harder at L1).
- `nude_hf_clean` -> `nude_hf_screen` (138 MIT NSFW, `f37n` balanced): L1 79.7% -> 76.8%, L2 95.7% -> 91.3% (folder includes some non-nude lingerie/swimwear).
- Total on `locked_stress_v2` (`f34m` -> `f37n`, balanced): hard negatives 41 -> **37** of 765 (5.36% -> **4.84%**), L3-at-L2 25 -> **14** of 51 (49.0% -> **27.5%**), L2 strong 113/138 (81.9% both), L1 nude 458 -> 459 of 547.



