# Training runs ledger

Status, conclusions and next steps first; then one row per run. Measured details: `ml/RESULTS.md`. Update this file in the same
change that downloads a run's results. **Full cards, plans and day-by-day notes until 23 Dec 2026 (including the rejected plans):**
[docs/archive/ml-runs-until-2026-12-23.md](../docs/archive/ml-runs-until-2026-12-23.md). It is history: where it disagrees with this file, this file wins.

## Current state (24 Dec 2026)
- App model: **f29f** (`mv4s`, 320, FP16, GPU; spike phone and Play internal 0.5.0-beta7 since 24 Dec). Thresholds and rule: `ml/calibrate_app.py` (operating points: RESULTS.md, 24 Dec).
  Rollback: `ml/out/f19_ema_modesty_320.*`. Cell map in the app: `cellmap_ph2b_d4`; candidate `cellmap_ph5` @0.25 (user's OK needed).
- **The teacher is an average (mean of the logits)** of ft8, ft10, ft11, ft12 and ft13; every one of them alone is at ft8's level (RESULTS.md, 24 Dec). It meets both paid targets
  (L1 99.6% recall / 19% covers, L2 96.6% / 4%). **What is left is the phone model's generalization.**
- **f29f is the best phone model:** 78 minutes from f24, three teachers score every view online and their pooled features are learned too. At both paid targets inside the noise; the paid
  operating point is the app's STRICT setting, the default (BALANCED) keeps f19's recall with fewer needless covers.
- **Thong-type garments at level 2 instead of level 1** is still open (user); no longer urgent, f29f is under the level-1 limit without it.
- **f30a, the long training, is done (24 Dec, 13:38; RESULTS.md): 12.5M views, $4.2; $7.0 of the $8 that the user allowed on Modal are used.** Locked v7: both paid targets with room (strict level 2: 97.1% / 7.0% needless instead of 16.6; level 1: 99.6 / 19.2). Real use: 2 needless covers instead of 17, 11 of the 50
  reports instead of 19 (beta7's thresholds). **Use f30b = `ml/out/f30/f30b.pt`: the same weights with the value of black repaired** (`ml/fix_black.py`; bfloat16 training had made f30a blind to wide photos in float32, RESULTS.md):
  real use 4 needless covers instead of 17, 10 of the 50 reports instead of 19, exposed 16:9 pictures 90% caught (f30a 82%). **Not on the phone yet: export, then ask the user.**
  No more GPU on Modal without a new OK (about $1.9 of free credit until 1 January).
- **Next: f31 on Kaggle's free T4 x2 from 26 Dec 08:00 PC time** (`ml/kaggle_long`, branch `fast-data`), from f30b, with more DIFFERENT pictures (the exam says that they come first):
  - packs ready: `modesty-long-pack-base` (396k rows), `modesty-long-pack-oi6` (159k new Open Images photos). Running, free CPU: `modesty-app-screens-p0..p3` (regions of ~20,000 Android apps from
    MobileViews, MIT, cut by the app's own finder, child gate inside, <= 400 minutes each; scored by the teachers while training, no labels), `modesty-commons3b` (exposed Commons photos the training lacks).
  - before it: leak check of the app screens and of both Commons pulls against the test (`leaks7.py`) -> `--drop`; pack Commons with `modesty-long-pack-oi7`; upload f30b's weights to `modesty-f31-inputs`.
  - the trainer is ready (tested on a CPU, never on two T4s: watch its first 20 minutes): `--black .05`, exam and statistics in float32, `--pause` + `--state` (one cosine over two sessions), `--drop`,
    `--app-share`, another row order after a resume, wide strips among the imitated screens. Pass f30a's options (`make.py` passes only what it is given) and `--buffer` <= 12,000 (16 GB).
  - `modesty-tpu-probe` is QUEUED since 24 Dec 05:25.
- **Judge students with** `ml/teacher_distance.py` (choose a recipe: far less noise) and `ml/compare_students.py NEW --ref f29f` (decide). Teachers: `ml/score_teacher.py`, `ml/compare_teachers.py`.
- Locked test **v7** (24 Dec; v6 after a second look at the labels that the models dispute, RESULTS.md) decides (dev) and reports (test). Score as the app does: `OUTPUTS=zones LETTERBOX=stretch`.

| spec 2.3.4 paid-launch target (locked v7, 5 folds, level 2 with its own nudity threshold) | target | f19 | f24 | f24p | five teachers |
|---|---|---|---|---|---|
| L2 strong recall / annoying covers, phone regions | 97 / 20 | 96.8 / 23.9 | **96.9 / 18.1** | 97.2 / 19.0 | 96.6 / 4.2 |
| L1 nudity recall / covers of what is not nude | 99.5 / 25 | 99.4 / 56.4 | 99.6 / 61.3 | 99.6 / 41.6 | 99.6 / 19.1 |
| the same with thong-type garments at level 2 (not decided) | 99.5 / 25 | 99.5 / 45.0 | 99.4 / 36.6 | 99.5 / 29.8 | 99.5 / 5.6 |

f29f on the same targets: L2 96.9 / 16.3, L1 99.4 / 20.3 (two nudity thresholds). In the app (balanced): L2 91.2 / 5.6, L1 98.1 / 11.1; f19 as it was shipped: 91.0 / 7.8 and 94.8 / 6.9
(corrected 24 Dec: the calibration took regions of up to 604 px for small ones, RESULTS.md).

## Conclusions that hold
1. **Capacity is not the limit.** `mv4m` (f11) is no closer to ft8 on phone regions, and it is too slow on the Redmi. Stay on `mv4s`.
2. **The gap is data domain.** Real phone regions soft-labeled by ft8 helped (f19). Repeating the same images did not (f20), and neither did
   7,396 more regions with a full 30-epoch run (f21 = f19 within noise): more ft8-labeled phone regions of this kind are not the next lever.
3. **Who is wrong depends on the content** (same thresholds, f19 / ft8): feed no-person 4.9 / 1.6% and phone men 24.0 / 10.0% are mostly student
   errors; phone modest women 19.8 / 14.8% are mostly the teacher's.
4. **Training erases object knowledge, but that is not why it over-covers.** f22s recovered most of it (probe 0.818 -> 0.874, ImageNet 0.897) and covers
   did not fall. The student can fit phone images when they are not diluted, but mostly memorizes them (`ml/fit_gap.py`): the gap is generalization.
5. **Hard-negative packs per error type are whack-a-mole** (f14 icons, f16 phone views: one slice better, recall or other slices worse).
   OI photos are too easy to close the gap (f15).
6. **The Teacher Assistant adds nothing on phone regions** (f16 ~ f18). EMA: save raw and ema, pick on dev.
7. **Warm starts gave no proven gain from recipe changes** (f8, f20); they are fine for a data change (f19, ~75 min).
8. **Cleavage at level 3 does not help accuracy** (30 of 551 L2 positives): a product choice only.
9. **Test sets:** L2 strong is now usable (602 test positives). L1 is not (378, mostly Commons photos, few screens): ~1,450 are needed to prove the target.

## Next steps, in order
1. **f21: done, no gain over f19** (RESULTS.md). f19 stays in the app. f21 is the baseline for f22 (same recipe, one change).
2. **f22s: done, hypothesis rejected** (RESULTS.md). The full f22 (`ml/kaggle_f22`) is dropped. f19 stays in the app.
3. **f23 is replaced by f27 / f28** (the long training with the averaged teachers scoring every view online).
4. **Teacher ft10, done (history of its labels):** modest women + leggings/tights without a skirt -> level 3 (guide v6 field `leggings_no_skirt`, in
   `levels.L3_ZONES`; trousers are not covered at any level since level 4 was cancelled; user, 22-23 Dec).
   - Labels: `ml/out/gemini_v6/ORCHESTRATOR.md` (running again: ~2,000 of 10,490 on 23 Dec, ~400 per hour; built by `ml/build_gemini_v6.py`, priority A, B, C, D); the user started it on 23 Dec.
     A01 = 150 locked-v5 regions: merge ONLY `leggings_no_skirt` -> locked v6. B/C = modest women, D = ft8 unsure or strong exposure.
   - **Do not wait for all 10,490 (23 Dec 23:45).** The quota may end first, so the parts that had not started (C06-D36) were refilled in place, same images:
     1. ft8 strong 0.42-0.95 (1,936 regions from 189 searches, one per search in every round), with 150 random clear-exposure rows (>= 0.95) spread over the first 900;
     2. 0.15-0.42 (1,091); 3. the rest, >= 0.95 last. **A part's letter no longer tells its kind:** use the id's letter or the ft8 score. Originals:
     `ml/out/gemini_v6/batches_before_reorder/`. Train when group 1 is labeled (up to C19) or when the quota ends. Why: RESULTS.md, 23 Dec.
   - Check / merge: `ml/merge_gemini_v6.py` (`--write` when parts are complete; the `teacher_rows.json` / `leggings_test.json` of 23 Dec 20:20 hold only the first 8 parts, so run it again before any training). Spot check 23 Dec: `seen` matched 16 of 16 images. Check more parts later. Gate before any GPU: a linear head on SigLIP vectors reaches AUC >= 0.9 on the
     v6 dev leggings positives. Level-2 numbers must not move; report leggings recall separately.
   - **Haiku labels too (user, 24 Dec), one vote, its level is good enough** (what it misses: RESULTS.md, 24 Dec). Its parts: `ml/out/gemini_v6/haiku/batch_H01-H24` (1,184 border
     regions; H01-H18 hide 4 control images each); instructions `haiku/TASK.md`. The same images were moved to the end of Gemini's queue (now C06, C13 and later hold other images;
     originals in `batches_before_haiku*/`), and where both answer, Gemini's counts. No second look: `ml/build_ft10.py` leaves the weak answers unknown.
   - **Pack built on 24 Dec, 00:59 PC time:** 3,544 new rows (2,446 Gemini, 1,098 Haiku): 1,289 modest women, 692 exposed, 404 without a woman, 327 leggings, 60 men; 1,471 of them
     where ft8 is unsure (0.42-0.95). Gemini goes on labeling: run steps 1 and 2 again (one minute) right before the upload.
   - **Do not wait for all of Gemini's queue** (6,500 left at ~380 an hour, more than half of them images ft8 is already sure about). What still matters is where ft8 hesitates at
     0.05-0.42: half of f19's covers on modest phone women and nearly half of those on objects are there. 1,806 such images moved from Gemini's queue to Haiku: H25-H37 (0.15-0.95, 643,
     done 01:22 PC time on 24 Dec), H38-H61 (0.05-0.15, 1,163, done 03:27). ft10 used what was labeled at 01:16 (4,339 rows), ft11 all of it (6,153).
   - **Order of work:** 1. `merge_gemini_v6.py --write --partial`; 2. `build_ft10.py --write`; 3. upload `ml/out/ft10_inputs` (dataset `modesty-ft10-inputs`: labels + f19_best_ema.pt,
     no images); 4. push `ml/kaggle_ft10` (T4, ~45 min of training + ~20 min re-scoring of the student's images); 5. `locked_test.py eval` + compare with ft8 on locked v6;
     6. `ml/kaggle_f24` (f19's recipe, teacher = average of ft8 and ft10, ~100 min). Steps 1-6 were done on 24 Dec (user's OK for 3 and later).
   - **Sleeves (user, 23 Dec):** covered at no level, however short. `levels.L3_ZONES` and `dataset.py` follow; `z_upper_arm` stays as an output. The packs already on Kaggle
     still hold `t_casual` = 1 for them: `ml/kaggle_ft10` turns the 3,888 such rows to unknown. Locked v6 (24 Dec, now the default) recomputes `t_casual` as well.
   - **Men (user, 23 Dec):** shirtless men are never covered, so `man_partial` rows are negatives for nudity and strong. `t_manpart` stays only as the person gate.
5. **Final student** = the better recipe + the averaged teacher, then calibrate to the spec 2.3.4 operating point and re-check phone speed.

Also open:
- `ml/data/domain_gap` train rows (~1,600) are not wired into training. Use ft8 soft labels but leave `t_woman` unlabeled (its recall there is 66%).
- `train_student.py --drop ml/out/data_drop.json` (-18% rows) and `--zone-weight 0.2` / `--attn-pool` are implemented and never tested in a run.
- Error reports keep suspected-nude images since 23 Dec (server deploy and phone install pending). The strict child gate (0.05) drops harmless crops
  too (sketches: child 0.53; 11 of 22 older FP crops). User, 23 Dec: the developer's own reports marked `no_person` skip the gate
  (`collector_ingest.dev_saw_no_person`); everything else still passes it.
- Cell map: staggered grids (Temu) still merge; they need cuts that are not full-length lines.

| run | date | data | recipe | time | result (dev tiles) | lesson |
|---|---|---|---|---|---|---|
| ft1 | 3 Dec | 15,940 hard-labeled rows (+1,500 no-person, capped at 10% weight) | 5 epochs x 24k samples, bs 64, lr 2e-5 backbone / 1e-3 head, OneCycle, masked BCE | 25 min | L2 AUC 0.980, annoying@95 7% | Fine-tuning beats linear heads (0.966) |
| ft2 | 4 Dec | ft1 data + 1,841 Gemini-labeled hard Open Images rows (`active4`, round 1) + 4,000 phone-layout crops (`phone_synth.py`) | ft1 recipe + deep-zoom crops `ZOOM_P` 0.25 (0-labels kept, 1-labels unknown) | 24 min | L2 0.984, annoying@95 6%; nude_test 0.911 (ft1 0.927, n.s.) | Phone annoying covers @95%: 13% (vs about 35% for ft1). This is the current teacher. Three changes at once (Gemini round 1, zoom, synth): their separate effects are unknown. |
| ft3 | 4 Dec | ft2 data + zone labels (Gemini v2 attrs, 1,805 Claude 2-vote images incl. 600 cut/phone-layout crops) | ft2 recipe, 15 outputs (`OUTPUTS=zones`) | 25 min | L2 0.983 (=ft2), nude dev 0.988; nude in layouts 0.923 (ft2 0.823) | Phone annoying @100% L2 recall 27% (ft2 54%). Current teacher. |
| ft4 | 4 Dec | ft3 data + 732 ext_web4 phone-layout crops (Claude 2-vote) | ft3 recipe | 25 min | L2 dev = ft3; nude clean 0.964, layouts 0.909 | No gain; bikini false covers at high recall worse. Run-to-run variance unknown: measure it (2 seeds) before trusting teacher deltas this small. |
| ft5 | 5 Dec | ft3 data + zones_claude4 (sheer/swimwear) + ext_commons2 (341) | ft3 recipe | 25 min | phone L2 0.968; nude clean 0.972, layouts 0.911 | No gain over ft3. |
| ft8 | 16 Dec | ft7 data + `modesty-ft8-packs` (2,639 Openverse rows incl. 371 `men_skin2`/`men_dressed2` x3 + 259 `fp_hard` x2) | ft7 recipe + sampling boost (`ml/kaggle_ft`), 5 x 44.6k | 44 min | feed L2 0.983 (fp@95 4.8% vs ft7 7.1%); nude_test dev 0.966 (ft7 0.957, ft3 0.961); shirtless men @98% L1 15% (ft7 29%) | **New best teacher.** Phone 509 L2 AUC 0.973, annoying @95% 4.4% (ft7 7.8%), nude FP 0%. Next students distill from ft8. |
| ft9 | 17 Dec | ft8 data (44,618 rows, 1,588 `shoulders_only`) | Modal L4 (`train_teacher_gpu`), 5 x 44.6k, `strong_sh_neg_weight=5.0`, `sh_sample_boost=1.5` | 21 min | feed L2 0.982; nude_test dev **0.968** (new record); phone `AUC_strong_vs_sh` **0.850** (ft8 0.808), sh@90 49% (ft8 68%) | Clears 8/9 real developer FP reports to `strong <= 0.10`. Distilling `f12` (`mv4s` + EMA) from `ft9`. |

## Students, 320 px input, distilled from the teacher in the "labels" column

Numbers in different rows come from different test sets: do not compare across rows; use RESULTS.md.

| run | date | arch | labels | what changed | verdict |
|---|---|---|---|---|---|
| v1-v3 | 2-4 Dec | MobileNetV3 Small | linear heads, then ft1 | first students; v3 = fine-tuned teacher + 84k rows | A fine-tuned teacher plus many unlabeled images was the big win |
| v4, v4l, v5l | 4 Dec | Small, Large | ft2 | better teacher; larger net; +88k rows | A better teacher did not transfer to Small; Large helped |
| v6z, v7 | 4-6 Dec | Large | ft3, ft7 | 15 zone outputs; UI negatives | v7 was the reference until f6; UI furniture false covers gone |
| v8, D | 7-12 Dec | mv4s, mv4m | ft3+ft7, ft7 online | MobileNetV4 with v7's recipe | Lost to v7: the backbone learning rate was too high |
| f1, f2 | 13 Dec | mv4m, mv4s | ft7 | backbone lr x0.1, 14 epochs | Fixed MobileNetV4: f1 ties v7 and wins on nudity; f2 loses |
| f3, f4, f5 | 13-14 Dec | mv4s, mv4m, mv4s | ft7 online | teacher sees the student's view (f5: crops only) | Helped medium (f4), not small |
| f6 | 14 Dec | mv4s | ft7 online on crops | 30 epochs | Longer training helps small; beta model until f10 |
| f7 | 15 Dec | mv4m @256 | ft7 | 30 epochs at 256 | Ties f6 at twice the latency |
| f8 | 15-16 Dec | mv4s | ft7 | warm start + 45k OI rows | No gain |
| f9 | 16 Dec | mv4s | ft7 + ft8 mixed | mixed teachers | Lost: never mix two teachers' labels |
| f10 | 16 Dec | mv4s | 100% ft8 | clean ft8 labels + 833 explicit rows | Big nudity gain (nude_test 0.912 -> 0.945) |
| f11 | 17 Dec | mv4m | ft8 | f10's recipe + EMA | Best scores then, too slow for the phone |
| f12 | 18 Dec | mv4s | ft9 | teacher ft9 | Lost to f10 |
| f13 | 18 Dec | mv4s | ft8 + TA f11 | Teacher Assistant + feature distillation | App model until f18 |
| f14 | 18 Dec | mv4s | ft8 + TA | + icon / modest pack x3 | Icons solved, recall lost; rejected |
| f15 | 18 Dec | mv4s | ft8 + TA | + 1,879 OI disagreement rows | Tie with f13 |
| f16 | 20 Dec | mv4s | ft8 | no TA, + phone-view pack w2 | Rejected by its kill criterion |
| f17 | 20 Dec | mv4s | ft8 | f16 with pack w1 | Best of f13-f18 on real phone regions (locked v5) |
| f18 | 20 Dec | mv4s | ft8 + TA | f16 + TA back | App model until f19 |
| **f19** | 22 Dec | mv4s | ft8 | f17 warm start, 8 epochs, + 9,903 real phone regions | **In the app.** Modest, real gain on phone regions |
| f20 | 23 Dec | mv4s | ft8 | f19 with the same phone pack at 25% of samples | No proven gain; not shipped |
| f21 | 23 Dec | mv4s | ft8 | 30 epochs from ImageNet, 17,299 phone regions | No gain over f19 (272 min) |
| f22s | 23 Dec | mv4s | ft8 | f19's recipe + `--preserve 1.0` | Objects remembered, covers not better (77 min) |

## Tried and not helpful: don't repeat without a new reason
- **A medium or a cascade on the phone:** `mv4m` janks scrolling (GPU) or takes 240-280 ms per region (CPU). Parked; reconsider only if the student-teacher
  gap survives step 4. The `mobilenetv4_hybrid_medium` export works (`ml/bench_arch.py`, `fused_attn = False`), phone speed never measured.
- **Other backbones:** HGNetV2-B0 is 1.5x (GPU) to 1.9x (CPU) slower than `mv4s`. LCNetV2, RepViT, StarNet, TinyCLIP, EfficientViT gave no better features.
- **Input tricks:** corner tiles, 448 / 512 without retraining, `LETTERBOX=stretch` in training, edge-slice augmentation.
- **SigLIP-so400m** heads or fine-tune, and Qwen2.5-VL as a labeler (~4 s per image; weak on nudity).
- **Label cleaning by disagreement** (~2% suspicious, no change), **more plain web crops**, **Openverse** and **generic Open Images** rows.
- **Per-region-size or colour rules** instead of a better model: they trade recall about linearly.
- **Batch-norm statistics re-estimated on phone regions** (24 Dec): they already fit; replacing them is worse.

## Data collection facts worth keeping
- Real phone packs: `ml/data/phone_train/pack.json` = 17,299 regions (`pack_r1.json` 9,903, `pack_r2.json` 7,396), child gate and locked-test copy check done.
  Queries: `apps/android-spike/tools/collect_train_queries*.txt`, disjoint from the locked-test queries.
- Round-2 topics came from where f17 and ft8 disagree: evening / modest dresses, hair and face close-ups, men in swimwear and combat sports, brides
  (false covers); small swimwear / sportswear shopping cards, surfing, leggings (misses).
- Facebook: `https://www.facebook.com/<page>` with `-p com.facebook.katana` opens the public page; search links open the personal feed (never collect there).
- 45k OI rows labeled by ft7: private dataset `nitayke/modesty-oi34-labels`; images are the outputs of `modesty-oi-fetch3` / `-fetch4`.
  **Never re-push those fetch kernels or the label kernels: a new version replaces their output.**
- PC limit: 7.4 GB RAM. Use the memory-mapped `half_imgs.npy` / `half_masks.npy`, not all `synth_*.npz`.
