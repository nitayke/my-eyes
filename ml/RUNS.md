# Training runs ledger

Status, conclusions and next steps first; then one row per run. Measured details: `ml/RESULTS.md`. Update this file in the same
change that downloads a run's results. **Full cards, plans and day-by-day notes until 23 Dec 2026 (including the rejected plans):**
[docs/archive/ml-runs-until-2026-12-23.md](../docs/archive/ml-runs-until-2026-12-23.md). It is history: where it disagrees with this file, this file wins.

## Current state (28 Dec 2026)
- **Newest and best model: f34m** (`ml/out/f34/f34m.pt` + `.json`, assets `ml/out/app_assets_066/`, spike build 0.6.6 (17) `ml/out/app_apk/spike_066.apk`, on the user's phone since 28 Dec): the mean of two full trainings of 28 Dec with teachers under guide v9 and drawings. As much found at levels 1 and 2 as f31v9h, a little less covered for nothing everywhere (each difference
  alone inside the noise), level 3 a third less needless covers for 2.5 points less found, a quarter fewer needless covers at level 2 on app screens (strict level 2 a draw, its threshold set by hand), 7 instead of 8 of the user's 65 reports, both missed photos of 27 Dec found (RESULTS.md). Weights for the next start: Kaggle dataset `modesty-f34-state`.
- **App model: f30g with the second view** (0.6.1, the user's phone and Play's open test): `ml/out/f30/f30g.pt`, assets `ml/out/app_assets_061/`. Rollback `ml/out/app_assets_beta8/` (f30b).
- **In the spike since 27 Dec 08:41 (0.6.2): f31g** = f31's final weights, levels 2 and 3 fitted again on our labels: `ml/out/f31/f31g.pt` + `f31g.json`, assets `ml/out/app_assets_062/`, 0.6.2, merged into `main`; Play got it in 0.6.3. As much found as f30g; needless covers at strict / balanced (locked v11): level 1 9.2 -> 6.9 / 4.0 -> 3.3%, level 2 5.6 -> 4.5 / 1.8 -> 1.6%, level 3 11.8 -> 10.9 / 5.2 -> 5.0%; on a
  public collection that nobody trained on a tenth of the needless covers, on app screens a quarter (RESULTS.md, 27 Dec). It has guide v8 (thong = level 2, open back alone = level 3); f30g does not. **The model file and `modesty_320.json` go into the assets TOGETHER.**
- **Photo map:** map100p @0.2 since 27 Dec (spike 11:13; Play open testing 0.6.3, versionCode 14, tag `play-14`; 8.7 ms on the Redmi against 7.4 for `cellmap_ph5`). It is in `app/src/main/assets` now, the spike has no override. Back to `ph5`: `ml/out/cellmap_export_ph5/tflite_all/cellmap.tflite` and the `cellmap.json` of commit 9ce9fec.
- **Teachers of the phone model** (chosen on DEV): `ft8+ft10+ft12+ft17*3+lp1_raw=40:40,ft15=30:30,lp2=30:30` (`ml/merge_teachers.py`; averages of weights are one network each). Teachers never train on test rows; new ones only with new labels.
- **What is left to learn from them: at most a factor of two** (needless at 97% of strong 2.1% against 1.0%, level 3 at 95% 6.7% against 4.3%). The gap is on phone-like pictures it never saw: there nothing moved after step 20,000 of f31. So the next training is about different pictures, not about steps.
- **Judge a student with `bash ml/judge_student.sh NAME WEIGHTS OUTDIR`** (locked v11, five folds, real use, reports; 17-28 minutes), then `ml/app_eval.py` (features from `ml/kaggle_app_feats/f31`), `ml/out/auto/pub` (public collection), `ml/export_tflite.py`. No `ml/mix_head.py` for students whose teachers were mixed (`nude_mix`).
- Locked test **v11** decides (dev) and reports (test): level-3 labels looked at, crowds of tiny people do not count at level 3, 142 new Commons photos. Level 3 is where nothing got better since f30g: the needless covers there are modestly dressed women, a third of them with a short sleeve.
- **GPU: VAST from now on (user, 27 Dec 2026; `ml/CLAUDE.md`), once the user has opened the account and saved the key.** Modal: the free credit of December is used up ($29.3 of 30), new on 1 January; nothing beyond it without a new OK. Kaggle: 30 GPU hours a week, new ones Saturday 08:00 PC time.

| spec 2.3.4 paid-launch target, strict setting, locked v11, five folds | target | f30g (app) | f31g (next) |
|---|---|---|---|
| Level 1: nudity found / covers of what is not nude | 99.5 / 25 | 99.4 / 9.2 | 99.4 / 6.9 |
| Level 2: found / needless on phone regions | 97 / 20 | 96.6 / 5.6 | 96.6 / 4.5 |

(Found is set by the thresholds: on all rows together the strict setting is at 99.6 and 97.0; out of fold it loses a little.) The balanced setting, the default: level 1 97.6 / 3.3, level 2 91.9 / 1.6, level 3 87.7 / 5.0.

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

## Now (28 Dec 2026, evening): this comes before the older list below
- **f35 (f34b's recipe, longer) was stopped at step 18,750 of 45,000 by a bug of `ml/improve/train.py`** (a broken ssh connection was read as the end of the job; fixed, tested) and is not started again: about $1.9 of the $7 are gone, no result. Its spec stays (40,000 steps).
- **f36 instead: new pictures of borderline clothing.** Why: RESULTS.md, "Where f34m still covers modest women". `modesty-women-p0` to `-p4` (free CPU, ended 28 Dec 23:53) kept 126,824 pictures: 96,787 close calls, 1,505 held out (`womenheld`), 150 near-copies of the locked test (in `ml/out/f36/women/drop36.json`, the leak check is done). The teachers of v9 are on Kaggle now: `nitayke/modesty-teachers-v9` (half precision).
  800 of them were labeled by Antigravity in two rounds: no measurable gain for a teacher (RESULTS.md, "Labels of 800 close calls"), so no more labeling; f36 uses the teachers' answers.
  Then: `ml/leak_sigs.py` against the locked test, a look by Haiku at `look.tar`, the teachers' answers on the machine before the training (as `ml/out/vast/draw.py`), a spec with `packs` + `women0..4`, `exam_rows` + `womenheld0..4`, `shares` with `/women/`. Money: only with a new OK of the user; free Kaggle hours from 2 January.

- **f36 is done: a draw with f34m, not for the app** (30 Dec, $2.91, machine destroyed; RESULTS.md, "f36"). The approval for money is used up.
- **f37n remains the best model (2 Jan 2027)** (30 Dec, $1.64, $0.75 left on VAST, machine destroyed): f37 = f36's recipe with `strong` by guide v10; f37n = the mean of f34m and f37 with the last layer fitted. Balanced level 2 covers 134 instead of 190 of 616 level-3 clothes at the same recall, everything else a draw (RESULTS.md, "f37n"). Files: `ml/out/improve/f37m/` on the PC, `f37/final/` in the project folder.
- **Modal runs f38 / f39 judged (2 Jan 2027, ~$11.5 of January's $30 credit spent; ~$18.5 left): none beats `f37n`, none shipped.** `f38a` (24k steps) improved teacher-exam metrics across all held-out sets (`phone` KL 49.3 -> 45.0), but `f38m` (`avg(f37m_raw, f38a_raw)`) and `f39m` tie `f37n` on `locked_test_v14` and lose 1 FN report at balanced (2/5 vs 3/5). `f39c_m` (12k continuation from `f38a` with 9% `/mistakes/`) significantly regressed on L1 nudity (98%: 2.78 -> 4.18%, 99.5%: 8.28 -> 11.56%) and collapsed FN recall to 1/5 even at strict (RESULTS.md, "Modal runs f38 and f39"). Next lever: keep `/mistakes/` at 1.5-2% (not 9-12%), train a longer 28-30k second seed from `f37m_raw` (or collect more labels of bare bellies / hip-high thighs and Instagram false covers) rather than high-LR short continuations.
- **Next: guide v10 as the target of `strong`, not more pictures** (user, 30 Dec: level 2 by how much of ONE zone is bare, zones never add up, bare shoulders never count; labeling guide 4.1). It replaces the v9 zones' rule of RESULTS.md, "Why level-3 clothing is covered"; what stays from there is that the teachers' `strong` is not to be copied. Steps:
  1. Labels: done, 637 usable (`level-border/labels_v10.jsonl`) + 420 more women pictures (`level-border/amounts_women_420.json`), both in the project folder.
  2. Two new answers of the teachers, "most of the belly" and "thigh to the hip": done, they tell them apart (RESULTS.md, "Guide v10: the teachers can tell"). The new `strong` = the highest of swimwear, breast skin and these two. Beside it more weight for men, drawings and nobody where f34m suspects nudity: half of the false covers of 30 Dec.
  3. Locked test v13 under v10: done for the public rows (30 Dec); the PC-only level-2 rows are set aside until somebody looks at them on the PC. f34m on it: RESULTS.md, "Locked test v13"; its balanced `t_strong` goes .098 -> .17 (merged 30 Dec, PR 7).
  4. The free check is done and gives a model of its own: **f34n** = f34m with the row of `strong` fitted again (`ml/refit_strong.py`, `ml/f34n_strong_row.json`; RESULTS.md, "f34n"): balanced level 2 covers 162 instead of 190 of 616 level-3 clothes at the same recall. Left before the app: `real_use.py` on the PC, export, `ml/small_child/run.sh` on it. More needs a training (`train_long.py --strong-heads teacher_heads_v10.npz`): the spec is ready (`ml/improve/specs/f37.json`, one run; the last layers are `ml/teacher_heads_v10.npz`; not with `judge_student.sh`, whose refit has the labels of v9), judge it against f34n, not f34m: one short run on what is left on VAST ($2.39, user 30 Dec, no top-up) or on free Kaggle hours (from 2 Jan), on from f34m, judged by `ml/l2_compare.py` on v13. A small-child output only if the thread of the small children asks for it (it tries first without a training).

## Next steps, in order
Notes and plans of 24-27 Dec, word for word: [docs/archive/ml-runs-2026-12-24-to-27.md](../docs/archive/ml-runs-2026-12-24-to-27.md).

1. **0.6.2 with f31g on the user's phone** (asked for in the morning summary of 27 Dec), then the user's own false-cover reports of the new model. The best measure there is now is the cover log, only when the user asks (`ml/cover_log_pull.py`).
2. **f32: f31's final weights go on with different phone-like pictures** (`ml/kaggle_long/f32.py`), and with more weight on level 3: there the phone model is two to three times worse than its teachers (modest women covered at 88% of level 3 found: teachers 7.9%, f31g 22.0%; a short sleeve taken for a bare shoulder
   by the teachers in 6 of 27, by f31g in 15). `casual` 1.2 instead of .7 and `reveal` 1.2 instead of 1 in the loss, 15% of every batch for women about whom level 3 has something to say. No new training of the teachers: they know it. Everything else is f31's recipe.
   - Pictures: `ml/kaggle_social` (job `modesty-social`, two T4s, about an hour): ~164,000 YouTube thumbnails, 66,000 pictures of women's fashion from Google Shopping, 31,500 from Instagram, 45,000 of clothes on models, some film posters. They come as files from one host, the child gate
     runs inside, the phone model and the teachers answer in the same job. 1.2% of them stay out of every training (`socheld`) to measure with (`--exam-rows`).
   - Before the training, on this PC: `ml/leak_sigs.py` against the locked test (v11's new pictures are in its list), then `ml/f32_lists.py`; pictures that the teachers call exposed and the phone model does not stay out (on web pictures three of four of these are the teachers' mistakes: clothes without a person, sleeveless tops); those that only the
     phone model calls exposed are drawn more often.
   - Emojis as pictures of nobody (`ml/emoji_regions.py pack`: 10,328 regions, `"nobody": true` = the teachers are not asked). f31g still covers 3.0% of the people and hand emojis it never saw at level 2.
   - State: 166,646 pictures kept, 139 near-copies of test pictures out, check run passed, `modesty-long-f32full` pushed 27 Dec 10:55 (30,000 steps, about 5 hours), running since 12:25: after 55 minutes of the log 4,000 steps, `skipped` 0, `gap` .047. Judge it also on the eight reports of 27 Dec (RESULTS.md).
   - Watch in the first 20 minutes: `skipped` ~0, `gap` falling. Judge it like f31g; it goes to the user only if it is better.
   - Ended 27 Dec 16:58, 30,000 steps. Its own exam, start -> end, needless at 93-99% of the teachers' strong: unseen phone regions 6.13 -> 5.58, unseen social pictures 5.9 -> 1.64, public 2.1 -> 2.54; nudity 5.25 -> 4.94. **Judged: a draw with f31g on the locked test and on the user's screens, better only on social pictures** (RESULTS.md); not proposed for the phone, the next runs start from it.
3. **Next: the recipe, not a bigger net** (user asked, 27 Dec). f31 copies its teachers on phone regions that it trained on (0% needless) and fails on unseen ones (24%, RESULTS.md): it learns pictures by heart, each phone region was shown ~240 times.
   **f33 (27 Dec, two runs of 6,500 steps, one difference: `--mix`): blending two pictures does not help.** Unseen phone regions, needless: start 5.58, without blending 5.69, with it 7.66 (RESULTS.md). Both ended worse than f32, their start: a short run from a finished model measures mostly the restart.
   No full run with `--mix`. Next lever, in a full run when the hours renew on 2 Jan (0.86 GPU hours are left until then): fewer repeats of a phone region (`--phone-share`), then `--dropout` / `--wd` (now 0 / .02).
   Already tried in short trials without gain (24 Dec): loss centred on the thresholds, views with a large loss drawn more often, less colour change.
   **Done 28 Dec as f34 (VAST), both at once:** teachers under v9 and fewer repeats. The cause of the repeats was the T4: three teachers there answer 96 views a second, so f32 used each view 9 times; on an RTX 4090 3 times.
   **Next full run (Kaggle from 2 Jan, or VAST in North America, $1.1/h, ~5 h with the preparation):** on from f34m with `phone_share` .07 and longer (the distance still fell at the end), more kinds of pictures that nobody showed it yet: dressed women on phone screens first (42 of the 98 false-cover reports), dressed men, objects.
   The recipe is `ml/vast/` (make_jobs.py f34); on a T4 the teachers' answers should be stored once instead of asked online.
4. **The map:** a few days of use on the user's phone, then Play with the user's OK.
5. **Guide v9 (27 Dec 2026, `docs/labeling-guide.md`, `ml/levels.py`):** one bare belly or upper thigh alone is level 3, 2+ of {belly, upper thigh, bare shoulder | low neckline} stay level 2 (`levels.to_v9`).
   - Done 27 Dec: `locked_test_v12` (the default now), and f31g's level 2 fitted again: **`ml/out/f31/f31v9h.pt` + `.json`, needless at level 2 1.6 -> 1.2% at the same found, his 61 reports 9 -> 5** (RESULTS.md). In the spike build 0.6.5 (16), `ml/out/app_apk/spike_065.apk`, assets `ml/out/app_assets_065/`; not installed yet.
   - But 40 of 51 pictures of one bare zone are still covered at level 2. **So the full run of 2 Jan needs teachers under v9 first:** the linear teachers (`lp1`, `lp2`) can be fitted again on this PC, the fine-tuned ones (`ft15`, `ft17`) with `ml/kaggle_ft14` (`GUIDE=v9`, the default there). One change per run: v9 teachers first, fewer repeats of phone regions after it.
   - `to_v9` turned an unknown level 3 into "no" on 1,776 of the hard pictures; fixed 27 Dec in `levels.py` and `kaggle_ft14/run.py`. Rows need their zones: use `list_hard_all_v9.json` with `--guide v9`, never `list_hard_all.json`.
   - **The older teacher rows had not been converted** (a zone unknown = the old label stayed): fixed 27 Dec, `levels.strong_v9`, the same function in `kaggle_ft14/run.py`; one zone alone or nothing on record = unknown.
   - **Order on VAST:** v9 teachers, judged on dev against today's; then two full runs side by side with them, one with fewer repeats of phone regions. If neither beats f31v9h beyond the noise: stop, and collect different screens instead.
   - **A pack of drawings** (cartoons, illustrations, comics; child gate, then the teachers' answers, no labels): four of the seven false covers of 27 Dec evening are drawings called nude, and the teachers get them right.
   - `women4` parts 21-38 are not labeled. No bulk labeling with our own agents since 27 Dec (user); batches for Antigravity go through the user.

Also open:
- `ml/data/domain_gap` train rows (~1,600) are not wired into training. Use ft8 soft labels but leave `t_woman` unlabeled (its recall there is 66%).
- **The PC's disk was full (0 MB) on 27 Dec 17:19** and a judging step died of it: one judging needs ~180 MB. 50 GB are free since the evening (the user had the emulator, the Premiere and npm caches and the Docker data deleted). Look at `df -m /c` before a big download.
- `modesty-tpu-probe` (20 TPU hours a week, never used) has been in the queue since 27 Dec 00:40.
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
| **f29f** | 24 Dec | mv4s | three teachers online | from f24, 396k rows, 30% real phone regions, also learns the teachers' picture vector (78 min on two T4s) | In the app for a day (0.5.0-beta7) |
| **f30b** | 24 Dec | mv4s | five teachers online | f29f + 12.5M views on an A100 (92 min), black repaired | In the app (beta8): both paid targets reached at the strict setting |
| **f30g** | 25 Dec | mv4s | our labels, last layer only | f30b's last layer fitted on phone regions and hard pictures, nudity mixed with reveal, second view | **In the app** (0.6.1) |
| **f31g** | 27 Dec | mv4s | three teachers online (new ones of 26 Dec) | f30b + 23M views on two T4s, 839,868 rows, last layer fitted again | Better than f30g everywhere; waits for the user's OK |
| f32g | 27 Dec | mv4s | f31's teachers | f31's final weights + 163,777 pictures of social networks + emojis, 30,000 steps (5.3 h on two T4s) | A draw with f31g, better only on social pictures (needless 5.9 -> 1.6%); not shipped |
| f33mix0, f33mix5 | 27 Dec | mv4s | f31's teachers | f32's final weights, 6,500 steps each, without / with blended pictures | Blending is worse on unseen phone regions (7.66 against 5.69%); both worse than their start; not judged further |
| ft19, ft20 | 28 Dec | SigLIP base 224, SigLIP 2 base 320 | labels, guide v9 | three epochs on from the mean of ft8, ft10, ft12, 3 x ft17 / from ft15, 35 min on an RTX 4090 each | They know v9 (one bare zone: strong .92 -> .57); as a committee not better than the old one on DEV (2.1 against 1.1%, noise). `ml/out/ft19_vast`, `ft20_vast` |
| f34a, f34b | 28 Dec | mv4s | `ft19*6+lp1v9_raw`, ft20, lp2v9 | f32's final weights + 120,912 drawings, 30,000 steps, 2.8 h on an RTX 4090 each; real phone regions 20 / 7% of the views | Both a little better than f31v9h, b better than a on public pictures and drawings |
| **f34m** | 28 Dec | mv4s | | mean of f34a and f34b | In spike 0.6.6; superseded by f37n |
| f31v9h | 27 Dec | mv4s | our labels, last layer only | f31g's level 2 fitted again under guide v9 | Needless at level 2 1.6 -> 1.2%, same found; one bare zone alone mostly still covered; not in a build yet |
| **f37n** | 30 Dec | mv4s | v9 teachers + `teacher_heads_v10` | mean of f34m and f37 (30k steps, guide v10 `strong`), refitted L3 + `strong` | **Best model.** L3 clothing at L2 balanced 190 -> 134/616; 3/5 FN reports caught |
| f38m | 1 Jan | mv4s | v9 teachers + `teacher_heads_v10` | Modal L40S, 24k steps from f37m_raw (`f38a`) + `/things/`, mean with f37m_raw | Teacher-exam improved (`phone` KL 49.3 -> 45.0), draw with f37n on locked v14 & reports (FN 2/5 vs 3/5); not shipped |
| f39m, f39c_m | 2 Jan | mv4s | v9 teachers + `teacher_heads_v10` | Modal L40S, 12k steps (`f39a` from f37m_raw, `f39c` from f38a_raw) + `/mistakes/` 9% | `/mistakes/` overfit mid-run; `f39m` draw with f37n (FN 2/5); `f39c_m` regressed on L1 nudity (4.18 / 11.56%) & FN (1/5); rejected |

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
