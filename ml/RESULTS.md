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
