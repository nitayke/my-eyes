# Training runs ledger

Status, conclusions and next steps first; then one row per run. Measured details: `ml/RESULTS.md`. Update this file in the same
change that downloads a run's results. **Full cards, plans and day-by-day notes until 23 Dec 2026 (including the rejected plans):**
[docs/archive/ml-runs-until-2026-12-23.md](../docs/archive/ml-runs-until-2026-12-23.md). It is history: where it disagrees with this file, this file wins.

## Current state (24 Dec 2026, evening)
- App model: **f30b** (`mv4s`, 320, FP16, GPU; spike phone and Play internal **0.5.0-beta8**). Thresholds and rule: `ml/calibrate_app.py` (operating points, phone check: RESULTS.md, 24 Dec).
  Rollback: `ml/out/app_assets_beta7/` (f29f, model + thresholds). Cell map in the app: `cellmap_ph2b_d4`; in the spike since 26 Dec `cellmap_ph5` @0.25 (`app/src/spike/assets`; the user's OK; installed 26 Dec 19:07, the file on the phone is the one that was built), to be tried there before Play gets it.
- **f30b = f30a (92 minutes on an A100 from f29f, 12.5M views, five teachers online) with the value of black repaired** (`ml/fix_black.py`). Never use f30a. Both paid targets with room at the app's STRICT
  setting: level 2 97.2 / 8.2 (target 97 / 20), level 1 99.6 / 17.4 (99.5 / 25). BALANCED, the default: 91.0 / 3.0 and 98.1 / 8.5.
- **The teacher is an average (mean of the logits)** of ft8, ft10, ft11, ft12 and ft13; every one of them alone is at ft8's level.
- **What is left is half the teachers' and half the phone model's:** of f30b's 105 needless covers (without the level-3 groups) 51 are the teachers' too, mostly men in swimwear or shirtless and crowded beaches
  (RESULTS.md, "The teachers' own errors"). So the teachers come first now.
- **Unseen pictures gain almost as much as trained ones** (79% on public photos, all of it on imitated screens): more steps and more photos both still pay.
- **No more GPU on Modal without a new OK** ($7.0 of the $8 that the user allowed are used; about $1.9 of free credit until 1 January).
- **Judge students with** `ml/teacher_distance.py` (choose a recipe: far less noise) and `ml/compare_students.py NEW --ref f30b` (decide); real use and the reports: `ml/real_use.py`. Teachers: `ml/score_teacher.py`,
  `ml/compare_teachers.py`.
- Locked test **v10** (27 Dec; `ml/locked_test.py`) decides (dev) and reports (test). Score as the app does: `OUTPUTS=zones LETTERBOX=stretch`. Score caches are kept by sha1, so a new version needs no new scoring.
- Thong-type garments are level 2 and an open back alone is level 3 since 26 Dec (user; guide v8, locked v9 and later). The app still covers thongs at level 1 until a model fitted to the new rule is in it.

| spec 2.3.4 paid-launch target (locked v7, 5 folds, level 2 with its own nudity threshold) | target | f19 | f24 | f24p | five teachers |
|---|---|---|---|---|---|
| L2 strong recall / annoying covers, phone regions | 97 / 20 | 96.8 / 23.9 | **96.9 / 18.1** | 97.2 / 19.0 | 96.6 / 4.2 |
| L1 nudity recall / covers of what is not nude | 99.5 / 25 | 99.4 / 56.4 | 99.6 / 61.3 | 99.6 / 41.6 | 99.6 / 19.1 |
| the same with thong-type garments at level 2 (not decided) | 99.5 / 25 | 99.5 / 45.0 | 99.4 / 36.6 | 99.5 / 29.8 | 99.5 / 5.6 |

f29f on the same targets: L2 96.9 / 16.3, L1 99.4 / 20.3 (two nudity thresholds). In the app (balanced): L2 91.2 / 5.6, L1 98.1 / 11.1; f30b: 91.0 / 3.0 and 98.1 / 8.5; f19 as it was shipped: 91.0 / 7.8 and 94.8 / 6.9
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
0. **f30g + second view IS IN THE APP since 25 Dec (0.6.1: the user's phone and Play internal testing; asked for by the user), no training** (model `ml/out/f30/f30g_320.tflite` = f30c with level 3 fitted on our labels of phone regions (f30d) and
   level 2 on those and the pictures of the labeling rounds, `ml/refit_head.py`). Fit again when more labels are in. The model
   file and `modesty_320.json` go into the assets TOGETHER: the thresholds of one are wrong for the other. Rollback: `ml/out/app_assets_beta8/`.
   **Overnight of 25-26 Dec (the user is away until Saturday evening; no phone, no Play):** (a) labels `women3` (49 parts, one Haiku coordinator on `ml/out/auto/label_queue3.md`), then `label_round.py read`, a look at the surprising ones,
   `build_hard.py write ...`; the old rows are done (`fix_old.json` 6,090 rows, 5,475 of them from the audit); (b) SigLIP 2 vectors: Kaggle `modesty-probe-feats-p0..p4` and `ml/out/auto/embed_sl2.sh` (starts when the labels are complete)
   -> `probe_teacher.py lp2`; (c) before 07:30 the lists to `modesty-f31-inputs`, `make_check.py` and the rehearsal; (d) 08:01 the teachers' training; (e) app fixes from two reviews (`ml/out/auto/reviews/code.md`, `ux.md`) in the
   separate working copy `../my-eyes-app`, branch `app-polish`: not merged before a test on the phone. Wake-ups are set for 21:22, 02:22, 07:24, 08:03, 12:31, 17:31.
   **The trainer is fixed and tested on this PC (25 Dec, commit 1dc81af; review: `ml/out/auto/reviews/trainer.md`)**: two T4s, pictures of the buffer in the computer's memory, compile with two threads, pause and resume with another
   length. It has never run on real T4s. **All jobs of f31 come from `ml/kaggle_long/f31.py`** (`check|a|b|c`).
   **What happened on 26 Dec:** `long-f31a` (08:04) and `long-f31b` (08:44-13:53) taught NOTHING: compiled in float16, the gradient of `f.amax((2, 3))` is not finite, and the gradient scaler skipped every one of ~26,000 steps in silence.
   6 GPU hours lost. I had called the first 25 minutes good because the loss was finite; I had not asked whether it falls (`gap` stayed .16, `feat` 1.017 = the value of a guess; f30a: .129 -> .055 and .51 -> .33).
   Found by the successful-step count in `state.pt` (0 of 1,620), named by `ml/kaggle_long/probe.py`, fixed with `max_pool2d`. The trainer now counts skipped steps in its log and stops when more than half are.
   Speed that is known all the same: .62 s a step of 512, 9 minutes for packs and merged networks, 6 for the first exam.
   **f31 starts again from f30b, 45,000 steps in one session: `long-f31full`** (`f31.py full TEACHERS`, `-t 32400`, 8.5 hours, pauses at 500 minutes) with the committee chosen on DEV:
   `ft8+ft10+ft12+ft17*3+lp1_raw=40:40,ft15=30:30,lp2=30:30` (RESULTS.md, the new teachers). In its first 20 minutes `skipped` must be ~0, `gap` must fall below .13 and `feat` below .6.
   **It ran 16:25-22:50 and learned** (16 skipped steps, `gap_new` .1032 at 5,000 steps -> .0738 at 35,000 -> .0668 at 38,000) and then ended with an error at step ~38,000: in `scored()` of `train_long.py` the student's thread set `probe` between the teachers'
   thread's two looks at it (a chance of 1-2% at every log line, so it came after 152 of them). Fixed. **`long-f31end`** (`f31.py end TEACHERS`, `-t 18000`) goes on from the `state.pt` of step 35,000 with the same curve: about 1.8 hours once it starts. (`long-f31rest`, pushed 22:53, can only fail when it leaves the queue: Kaggle had left out
   its source `long-f31full` because that job ended with an error. The state is in the private dataset `modesty-f31-state` now, and `ml/kaggle_push.py` checks the sources.)
   **The weights of step 35,000 after the refit (`k35g`) are already better than the app's model** (RESULTS.md, 27 Dec, locked v10): strict level 2 96.6 / 4.5 instead of 96.6 / 5.9, 13 instead of 32 needless covers of 780 regions of the user's own screens, 5 instead of 9 of the user's 61 reports covered at level 2. No gain yet on search results.
   **Guide v8 (user, 26 Dec evening) is in place for the judging**: `locked_test_v9` (thong = level 2, open back alone = level 3) and `levels.to_v8`, which `refit_head.py` applies to the phone rows and the `--also` lists. Still to use it: `build_ft14.py`, `build_hard.py`
   (`z_back` out of the level-2 zones), when the next teachers' data is built. The app's model learned the old rule: level 1 goes on covering thongs until the refit.
   Then the judging chain, tried on step 35,000: `head_feats` (21 minutes in all) -> `refit_head` (casual and reveal; women3 and women4 are in) -> `refit_head --targets t_strong --also hard.npz` -> `calibrate_app` -> `real_use` -> `app_eval` -> `export_tflite`, against f30g. **No `mix_head`**: f31's teachers were mixed already.
   **Whether another training follows is decided only after f31's final weights are judged** (27 Dec). If they still lag behind their teachers on search results: the public SigLIP 2 **large** is worth a quarter of the needless covers when it joins the committee, but is too slow beside the training on a T4. Two ways: one base network taught by the whole committee, then f32 from it on the T4s; or f32 on the free TPU (20 hours a week, never used). `modesty-tpu-probe` (pushed 27 Dec 00:03, in the queue) measures whether the TPU is fast enough.
   Today's teachers (in `f31.py`): `"teachers": "ft8+ft10+ft12+lp1_raw=35:35,ft11*3+ft13*3+lp2_raw*2=35:35,lp2=30:30"`, `"patch_from": "0"` (needs `probe_heads.pt` in `modesty-f31-inputs`; numbers: the end of RESULTS.md).
1. **Labels for the teachers** (guide v7: a limb without a clue to its owner is not a woman). Done: 871 screen regions (`label_e`) and 319 regions of body parts (`label_f`) -> `ml/build_ft14.py` -> `ml/out/ft14_inputs/ft14_extra.json`.
   The rounds since then, all in `ml/out/hard` (answers are files: the state is always `wc -l` of them; five Haiku agents at once, a sixth one hands out the parts of `ml/out/auto/label_queue3.md`):
   | folder | what | state, 25 Dec 13:10 |
   |---|---|---|
   | `hard-people2`, `limbs`, `women2`, `apps`, `apps2` | men, beaches, women, legs and arms, app regions | read, the surprising ones looked at (`checked.json`) |
   | `more` | 1,560 photos without a person (`sheets`), 1,560 men (`single_men2`) | read, looked at |
   | `drawn0`, `drawn1` | 3,349 drawings, statues, dolls, posters (`sheet_round.py --art`; both votes are put together by `ml/out/auto/split_drawn.py`) | read, looked at |
   | `audit` | doubted labels of the older rows (`ml/audit_old.py`, RESULTS.md) | clothes and level 2 done, `grid_rest` (10 parts) to come; then `audit_old.py fix` again |
   | `women3` | 2,250 women the phone model covers and the teachers are unsure of (`single_women3`, 49 parts) | to come |
   | `art0` | nude paintings and pin-ups: job `modesty-commons-art2` (`ml/kaggle_commons_art`) | gave up: the picture server let 238 through in 2.5 hours, 62 passed the child gate; not used |
   Then `build_hard.py write ml/out/hard/hard-people2 ml/out/hard/limbs ml/out/hard/apps ml/out/hard/apps2 ml/out/hard/women2 ml/out/hard/women3 ml/out/hard/more ml/out/hard/drawn0 ml/out/hard/drawn1`
   (without women3: 12,545 rows for the teachers, 12,150 photos drawn more often, 1,812 held out; it also writes `ml/out/auto/list_hard_all.json` for `ml/refit_head.py`).
   - The packs `oi9p0`, `oi9p1` (kernels `modesty-oi-fetch8-p0`, `-p1`) passed the leak check (`ml/leak_sigs.py`: one near-copy, in `drop.json`) and are in the teachers' kernel list; `oi10` (the art) still has to be checked. f31's packs have to be written again with them (`ml/kaggle_long/make.py`).
   - `fix_old.json`: 4,909 corrected older rows (`ml/build_fix.py`: nudity by a category's name only; `ml/audit_old.py`: the rest); the teachers' job wants this file in `modesty-f31-inputs`.
   Commons: job `commons3b` ran out of its time with 910 photos; they came back as the dataset `modesty-commons3b-out` (no near-copies of test pictures) and are packed: `modesty-long-pack-oi7` is COMPLETE with 3,114 photos.
2. **New teachers, 26 Dec 08:00 PC time (free T4 x2, ~4 hours, `-t 18000`):** `ml/kaggle_ft14`: ft14 (SigLIP 224), ft17 and ft18 (start from the mean weights of ft8 + ft10 + ft12 and of ft11 + ft13; three short epochs with the new pictures twice as often) on one GPU,
   ft15 (SigLIP 2 of 384 px at 320, for small people) then ft16 (SigLIP 2, 224) on the other. Look at `status.json`: the job ends well even if one teacher failed. `ml/kaggle_ft14/make_check.py` writes the same job for a free CPU (kernel `modesty-ft14-check`): run it after every change of the lists. Needs a new version of the
   dataset `modesty-f31-inputs` (copy ft14_extra, hard_extra, more, more_old, minors and fix_old from `ml/out/ft14_inputs` to `ml/out/f31_inputs`, then `kaggle datasets version` there): the version of 25 Dec 07:54 has the labels of that hour and no fix_old.json.
   Its data path was tried on a free CPU (`ml/kaggle_ft14/check`, 25 Dec): 54,796 rows, none without an image, the hard rows are ~6% of the views (12-15% when all are labeled), the three networks load. Score them on the PC (`ml/score_teacher.py` reads the input size from the file; `ml/compare_teachers.py`, dev), choose the average.
   **2b. Teachers that were never fine-tuned** (RESULTS.md, 25 Dec): `ml/probe_teacher.py` -> `ml/out/probes/lp1/ft_last.pt`, `ml/out/locked_v7_scores_lp1.json`. The same with SigLIP 2 ("lp2"): the vectors of the teachers' rows come from
   five free CPU jobs (`ml/kaggle_ft14/make_feats.py`, kernels `modesty-probe-feats-p0..p4`, pushed 25 Dec 16:30), those of the locked test and the hard pictures from this PC (`ml/out/auto/embed_sl2.sh`, log beside it). Then
   `probe_teacher.py lp2 ... ` with these files; f31's teachers are chosen on DEV among ft14-ft18, averages of weights with the public network, lp1 and lp2: as few networks as give the same quality.
   To do before that: `train_student.load_teacher` has to understand the key `unit` of these files.
3. **f31, the phone model:** `ml/kaggle_long` on T4 x2 from f30b, fixed `--steps` ~62k over two sessions (`--pause` + `--state`: one cosine), five or six teachers online. **Decided on 25 Dec: it waits for the new teachers** (the old ones learned 4,300 wrong labels, and the hours count, not the clock). It could start at once with the old teachers
   (`more` = more_old.json: photos whose label they contradict get weight 0), the second goes on with the best average of the new ones (option `teachers`, `more` = more.json).
   Tried on free CPUs on 25 Dec: all packs but oi8, 683,211 rows, 8,092 dropped; the first half stops at `--pause` and saves state.pt, a second kernel goes on from it with the same learning-rate curve.
   The second half with OTHER teachers was tried too (25 Dec 07:36): everything goes on but the maps to the teachers' features, which start anew and learn alone for `alone` = 1,000 steps. Give it `patch_from` = the places in the
   list of those that started from the first SigLIP at 224 (ft8, ft10, ft12, ft14; not ft11, ft13, ft15, ft16). Teachers of 224 and 320 px together work (the pictures are made at 320, the others get them reduced).
   - Packs: `modesty-long-pack-base` (396k rows), `-oi6` (159k new Open Images photos), `-oi7` (Commons), `-oi8` (`modesty-oi-fetch7-p0..p3`), `modesty-app-screens-p0..p3` (regions of ~20,000 Android apps from
     MobileViews, MIT, cut by the app's own finder; no labels, scored by the teachers while training).
   - The leak check of the app screens and both Commons pulls against the test is done (`drop.json`); `minors.json` (file names: held-out photos and those that may show a minor) goes on the same list.
   - New options: `nude_mix` .15 (the teachers' nudity asks reveal too), `more` (hard pictures 3-4 times as often), `drop`.
   - The trainer was tested on CPUs only, never on two T4s: watch its first 20 minutes. Pass all of f30a's options (`make.py` passes only what it is given), `--black .05`, `--buffer` <= 12,000 (16 GB).
4. **Then** `ml/mix_head.py` if it still helps, `ml/second_look.py`, `ml/calibrate_app.py NEW --look --folds`, `ml/real_use.py --app`, the phone, Play (ask the user).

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
