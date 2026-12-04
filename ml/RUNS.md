# Training runs ledger

One row per training run: what changed, how big, how long, what it scored, and what it taught us.
Details and tables: `ml/RESULTS.md`. Update this file in the same change that downloads a run's results.

**Test sets used below**
- **dev**: `eval_report.py`, `feed_test(part="dev")`: 579 web/feed crops, 214 L2 positives, 37 nude.
  Labels come from two Gemini models that agree.
- **phone**: `phone_label_eval.py` on `apps/android-spike/tools/build/label_set`. 290 real phone regions,
  48 L2 positives. Labels: Haiku agents following `docs/labeling-guide.md`.
- **annoying** = covers on a region with no woman or a modest woman.

## Teachers (fine-tuned SigLIP-base 224, `ml/kaggle_ft`, Kaggle T4)

| run | date | data | recipe | time | result (dev tiles) | lesson |
|---|---|---|---|---|---|---|
| ft1 | 3 Dec | 15,940 hard-labeled rows (+1,500 no-person, capped at 10% weight) | 5 epochs x 24k samples, bs 64, lr 2e-5 backbone / 1e-3 head, OneCycle, masked BCE | 25 min | L2 AUC 0.980, annoying@95 7% | Fine-tuning beats linear heads (0.966) |
| ft2 | 4 Dec | ft1 data + 1,841 Gemini-labeled hard Open Images rows (`active4`, round 1) + 4,000 phone-layout crops (`phone_synth.py`) | ft1 recipe + deep-zoom crops `ZOOM_P` 0.25 (0-labels kept, 1-labels unknown) | 24 min | L2 0.984, annoying@95 6%; nude_test 0.911 (ft1 0.927, n.s.) | Phone annoying covers @95%: 13% (vs about 35% for ft1). This is the current teacher. Three changes at once (Gemini round 1, zoom, synth): their separate effects are unknown. |

## Students (MobileNetV3 at 320 letterbox, `ml/train_student.py` via `ml/kaggle_kernel`, Kaggle T4)

| run | date | arch / params | labels (teacher) | rows | schedule | time | dev | phone | lesson |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 2 Dec | Small 1.2M, 4 outputs | linear SigLIP heads | ~20k | CPU | — | reveal AUC 0.914 | annoying 45-78% by app | Installed on the phone until 4 Dec |
| v2 | 3 Dec | Small, 5 outputs | linear heads | ~30k | 14 epochs | ~65 min | L1 0.880, L2 0.891, fp@95 51% | annoying 68% | — |
| v3 | 4 Dec | Small | ft1 (max of whole + 4 tiles) | 84,429 (incl. 62.5k Open Images "fetch1") | 14 x 40k, bs 96, lr 3e-3, soft-weight 1.0 | 87 min | L1 0.978 (fp@98 19%), L2 0.925, fp@95 44% | annoying 29% @95% recall | A fine-tuned teacher plus many unlabeled images is the big win. **Inside the current APK.** |
| v4 | 4 Dec | Small | ft2; nudity = mean(ft1, ft2) | 90,275 (+4k synth) | same as v3 | ~90 min | L2 0.941, fp@95 38%; L1 fp@98 43% | annoying 32% @95% | A better teacher did NOT transfer to the Small student |
| v4l | 4 Dec | **Large 3.5M** | same as v4 | 90,275 | same | ~105 min | **L2 0.951, fp@95 29.5%**, men 0.952; L1 fp@98 42% (noisy) | annoying 26% at v3 thresholds | Capacity helps. PC CPU: 65 ms vs 34 ms for Small. Phone speed not yet measured |
| v5l | 4 Dec (running) | Large | ft2 / mean nudity | ~190k (+87.7k Open Images "fetch2": men, dressed women, close-ups; 20k synth) | 14 x 60k | ~2.5 h est. | — | — | Tests "more targeted data" on top of capacity |

## Tried and not helpful (or not used): don't repeat without a new reason
- **Linear heads on frozen SigLIP-so400m** (3 Dec): lost to SigLIP-base. 7.5k "no person" negatives turned
  them into person detectors. Rule since then: cap no-person weight at 10%.
- **so400m fine-tune** (`ml/kaggle_ft_large`): cancelled. Slow on a T4, and base fine-tuning was already
  better than the linear heads. Revisit only if the base teacher plateaus on the phone set.
- **VLM probe** (Qwen2.5-VL-7B 4-bit, yes/no logits, `ml/kaggle_vlm`):
  - Alone: L2 AUC 0.976. Paired with ft1: 0.990, annoying@95 4%. A strong ensemble partner.
  - Weak on nudity: L1 AUC 0.933.
  - Too slow to label at scale: about 4 s per image per T4, 2,947 labels in 100 GPU-min (`ml/kaggle_vlm_label`;
    the KV-cache shortcut fails).
  - Its labels were never used in training. A possible future teacher-ensemble member for hard cases.
- **Label cleaning** (`ml/label_clean.py`): about 2% suspicious; dropping them changed nothing.
- **More plain web crops** (web_train3) and **Openverse** (2,382 CC photos): inside the CI for linear heads.
- **Fast loop saturation:** linear-head ablations (`ml/ablate.py`) stopped moving. Judge data with the
  fine-tuned teacher and the phone set instead.
- **A better teacher with the Small student** (v3 to v4): no gain at equal recall on the phone set.
- **Gemini budget:** $10 allowed by the user, about $8.6 spent by 4 Dec. Flash-Lite Batch costs about $0.0004 per image.
  Gemini refuses some nude images. Phone crops are never sent to Gemini.
- **Earlier in the project** (spec, plan): NudeNet does not measure modesty, and no threshold fixes that.
  Detection boxes were replaced by whole-region classification (plan section 2).

## Open questions and next levers (in order)
1. v5l versus v4l, compared at equal recall on the phone set. If data helps, fetch more (people in phone layouts).
2. Check nudity fp@98 on `nude_test` and `nude_screen_test` before installing any Large student.
3. Phone speed of Large in FP16 on the GPU delegate versus INT8 on the CPU. Then a cascade: Small on everything,
   Large only on uncertain regions (reveal 0.2-0.8 or nude > 0.1).
4. The `t_strong` output needs a teacher head first (the teacher has 5 outputs).
5. Grow the phone test set (more dumps, Haiku labels), then recalibrate the app thresholds on phone data.
   On the phone set, v3 at t_reveal 0.51 already reaches 100% L2 recall with 34% annoying covers.
