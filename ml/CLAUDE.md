# CLAUDE.md: ml (classifier pipeline)

Rules in the root `CLAUDE.md` apply here too (Hebrew replies, one session owns Kaggle and the phone, privacy).
Paths below are from the repo root. Commands: `ml/README.md`. **Run status and next steps: `ml/RUNS.md`
(the ledger; read it before planning a run).** Measured results: `ml/RESULTS.md`.

## The classifier
- Plan: [docs/ml-modesty-plan.md](../docs/ml-modesty-plan.md). MobileNetV3 at 320px letterbox, sigmoid outputs
  (`t_woman, t_casual, t_reveal, t_manpart, t_nude`; per-zone outputs `levels.ZONES` / `OUTPUTS=zones` since guide v4;
  `t_strong` = swimwear/underwear, clear breast/cleavage skin, or 2+ of `{belly, upper thigh, bare shoulders | low neckline}` since guide v9, 27 Dec 2026). Whole region classified and covered, no detector.
  Small: 30-56 ms/region on the phone.
- Teacher: fine-tuned SigLIP-base (`ml/kaggle_ft`), which beats linear heads. Students are distilled from it.
  **No teacher on the device** (the app must fit weak phones).
- **Shipped weights need a commercial-use license.** Ruled out: Ultralytics YOLO (AGPL, like NudeNet) and Apple
  MobileCLIP / MobileCLIP2 (weights under "Apple ML Research Model" license: research only, fine-tunes included;
  checked 13 Dec 2026). Check the weights' license (not just the code's) before proposing a new backbone.
- Levels are derived from objective visible-skin answers in `ml/levels.py` per `docs/labeling-guide.md`
  (v5: 1/10 size bar for women/nudity, implied nudity, girls 12+, drawings).
- **PhotoRegions is not final and keeps changing (user, 5 Dec 2026): never train on its exact crops.** Train on
  randomized crops around photos (jittered margins, partial cuts, UI around, as `fake_screen`) so the model fits any
  splitter. Test sets keep full screens + photo boxes; PhotoRegions crops are derived by a re-runnable script
  (`nude_screen_test_hr`).
- **Object size in the model input is what matters.** Crop to the photo before blaming the model
  (`tools/tiling_experiment.py`).

## Data
- Public images under `ml/data/` (gitignored): Fashionpedia (human attributes are POSITIVES only,
  absence is not evidence), Open Images, no-people negatives, men, Wikimedia Commons incl. adult nudity
  (`fetch_commons.py`: blocked subcategory words + strict SigLIP child gate, photos only; since 4 Dec the
  assistant MAY view adult nudity to debug (developer's decision); anything that may show a minor
  is dropped unviewed), phone-sized screenshots of public sites (`web_shots.py`), Openverse CC photos.
- **Cloud-first data storage (user, 2 Jan 2027):** all new public/sanitized training and test datasets must be uploaded to Cloudflare R2 (`ml/r2_sync.py push <local_dir> <prefix>`, what waits for upload: `docs/r2-uploads.md`, credentials in `~/.config/r2/env` or the gitignored `.env.r2`, never printed or committed) so all data is centralized in the cloud and this PC's tight disk stays free.
- **Any source is allowed since 27 Dec 2026 (user), porn datasets, web-scale collections and sets without a commercial license included** (until then: free licenses only, no porn, no web-scale sets).
  What stays (one exception since 30 Dec 2026, user: **fully dressed** children and faces, for the small-child output only, chosen by labels, unseen and unsaved, `ml/small_child`; children in diapers, swimwear or undressed never, generated ones neither): (a) the child gate on every picture before anybody looks at it, whatever may show a minor is dropped unviewed; (b) published datasets before scraping sites (accounts and this PC's address get blocked, and nobody
  checked who is in the pictures); from a web-scale set only pictures that its own safety score calls not explicit, nudity comes from sets made for it; (c) no locked test row in training, `ml/test_leak.py` / `ml/leak_sigs.py` on every new source;
  (d) each new source gets a line here: where from, license, how many. The license of the **weights** we start from still has to allow commercial use.
  Sources since then: `ml/kaggle_social` (27 Dec, all Hugging Face, one host; child gate inside, no locked row may be near them): `l3afai/youtube-thumbnails` (license "other", ~164,000), `Marqo/marqo-gs-woman-fashion` (Google Shopping, no license given, half of 131,705),
  `kkcosmos/instagram-images-with-captions` (license unknown, 31,512), `Marqo/fashion200k` (Apache 2.0, two of nine files, ~45,000), `skvarre/movie_posters-100k` (six files). Looked at and left out: a memes set (one template again and again), `scene-genie/instagram-dataset-big` (3% women,
  the gate drops 60%), a set of leaked selfies of a dating app (never). Emojis: `iamcal/emoji-data` (`ml/emoji_regions.py`). `markandey14/nsfw_detection_xl` (MIT) was only read to measure with, nothing kept.
  Drawings (28 Dec, `ml/vast/make_jobs.py draw`, 123,351 kept of all Hugging Face files, same gate and leak check; 4 of the 7 newest false covers were drawings): `wltjr1007/DomainNet` (clipart, infograph, painting, sketch; half of them; research use), `OmniSVG/MMSVG-Illustration` (cc-by-nc-sa),
  `Norod78/cartoon-blip-captions`, `Norod78/caricature-portraits-blip-captions-512` (no license given). f31v9h covers 1,268 of them (1%) at level 2 where the teachers do not: of 32 looked at all were wrong covers (animals, hands, noses, an ear).
  Women with borderline clothing (28 Dec, `ml/kaggle_women`, five free CPU jobs, all Hugging Face, same child gate; the phone model picks the close calls; leak check on the PC before use; license tags as given there, most have none):
  `MnLgt/fashion_num_people` (120 of 383 files), `sayeed99/human_parsing_fashion_dataset` (cc), `mattmdjaga/human_parsing_dataset`, `SaffalPoosh/deepFashion-with-masks` (apache-2.0 tag), `lirus18/deepfashion_with_captions`, `Marqo/deepfashion-multimodal`, `TryOnVirtual/VITON-HD-Captions` (apache-2.0 tag),
  `adhamelarabawy/fashion_human_classification`, `yuvalkirstain/pexel_people`, `lmms-lab-encoder/flickr30k`, `MnLgt/fashion_people_detections`, `lowem1/cc_news_images`, `robot-learning-group47/celebrities_dataset`, `97XingChen/wedding`, `ashraq/tmdb-people-image` (3 of 8 files).
- Collector reports from friends: `ml/collector_ingest.py` unpacks a ZIP (or pulls from the private collector server) into `ml/data/collector/<friend>/`;
  each friend is fixed to train OR test (spec 6.2.5). Since 17 Dec 2026 (user): after local PC screening to drop private
  photos of third parties/minors, public-feed and UI/icon crops from train-friends MAY go to Modal/Kaggle for training (never Gemini).
- **LOCKED TEST SET (user, 19 Dec 2026): `ml/locked_test_v1.jsonl` via `ml/locked_test.py`.**
  - **Complementary stress test (`ml/locked_stress_v2.jsonl`, 2 Jan 2027, via `ml/stress_eval.py`):** 1,634 frozen SHA1 rows across 17 blind-spot slices (757 Openverse CC + Flickr public-feed photos, SigLIP child-gated `< 0.12`, leak-checked, visually labeled under guide v10; 267 labeled `test_more` Commons photos; 60 real Redmi 13 blind-spot regions; 138 child-gated `< 0.05` `markandey14/nsfw_detection_xl` MIT test photos; 272 simulated phone-screen nudity cards; 140 55% scroll-edge crops). 391 child-gated `< 0.05` `markandey14/nsfw_detection_xl` train photos live in `ml/data/hf_nsfw_xl/train/`. Automatically excluded from training by `locked_paths_and_hashes()`.
  2,643 frozen files with
  sha1 + labels (feed_test, nude_test, explicit_test, phone label_set regions, the developer's FP reports). Every model
  comparison reports `locked_test.py eval` (false covers at equal recall, Wilson CIs, paired bootstrap). Never edit
  v1: label fixes or new sources make v2. **v12 (27 Dec 2026) is the default** (`ml/locked_test.py`: the newest) = v11 under guide v9: 67 rows of one bare belly or upper thigh alone moved from `l2_strong` to `shoulders` (level 3). v11 (27 Dec) = v10 + 15 fixes of level-3 labels, `slice: crowd` on 87 pictures of crowds (tiny people: levels 1 and 2 only) and 142 new Commons photos (nude, implied, not nude). After a new version: `ml/second_look.py NAME WEIGHTS --missing` scores the new rows. v10 (27 Dec) = v9 + 16 fixes of nudity labels that a phone model disputed (118 looked at; a handful of wrong ones had set the thresholds). v9 (26 Dec) = v8 + guide v8 (user, 26 Dec 2026): 51 thong-only nude rows (44 `nude_kind=string` from v7 + 7 v2-reviewed; 2 men with a thong stay nude) moved from `nude` to `l2_strong`, and 23 `back_skin`-only `l2_strong` rows moved to `shoulders` (19) or `level3_only` (4). v8 (25 Dec 2026) = v7 + guide v7 on 245 regions that show only parts of a body
  (slices `limb_unknown` = must not be covered, `limb_woman`; harder for every model than v7). v7 (24 Dec) = v6 + a second look at the labels that the models dispute (never compare numbers of two versions); its 39 images that may show a minor were deleted (24 Dec), so v5 and v6 fail the sha1 check. v5 (22 Dec 2026):
  v3 + 2,900 real phone regions + 340 domain-gap rows (v4), then second-vote fixes. v3 (20 Dec) = v1 + fixes v2 + fixes v3
  (`ml/locked_test_fixes_v*.jsonl`, Gemini Pro reviews; `--version v1|v2` for old numbers).
  11 v1/v2 files that may show a minor were deleted (20 Dec), so v1/v2 fail the sha1 check: compare old models on v3. `dataset.build()` and `pack_extra.py` refuse locked files. v5 test part: 602 L2-strong
  positives (v3: 66), but nudity is still 378, mostly Commons photos.
- **Test set (never trained on):** `dataset.feed_test()` = feed + feed2 (user's phone dumps, LOCAL ONLY) +
  web_test + every 6th Commons file (`is_holdout`). Labels = two Gemini models agreeing (prompt v2; older sets).
- **Phone test set:** `ml/phone_label_set.py` + `ml/phone_label_eval.py`. After the 10 Dec 2026 `tools/build` wipe
  (`apps/android-spike/tools/build/RECOVERY.md`) all label_set/label_set_r3 crops are back, and all 509 regions
  have labels since 14 Dec (321 relabeled by Gemini).
  Cell-map labels survive (`app_bench/cells*/labels.jsonl`, 596 screens) but the clean screens are lost; the rebuilt
  PNGs (`ml/ungrid_cells.py`) were deleted on 13 Dec 2026 (they trained artifacts). Recollected phone screens:
  `app_bench/cells_phone2/` (labels.jsonl + split.json, `cellmap.py --part phonetest`).
- **Open Images human-verified labels are used up for skin photos** (fetch3, 10 Dec 2026): after fetch1 + fetch2, 0 new
  people photos with swimwear/beach/fitness labels and 195 close-ups remained (31k dressed women, 42k men left).
- **Only the 1.74M "boxable" Open Images photos (the box-annotated subsets) are hosted on S3** (24 Dec 2026); ids from the 9M list mostly give 404. `ml/kaggle_oi_fetch5` / `fetch6` pick
  from them by machine labels, on free CPU kernels, with a child gate inside.
- **Open Images machine labels find skin photos, but most are not hosted** (fetch4, 10 Dec 2026): 38k picks (18k
  swimwear, 20k summer/fitness), 75% returned HTTP 404 from the S3 image host (all errors were 404, retries change
  nothing); 9.4k downloaded. Random machine-labeled ids 404 only ~15%. Open Images is about used up for swimwear.

## Labeling (any agent)
- **(user, 12 Dec 2026) Any agent (Claude, Gemini, etc.) may label images** per `docs/labeling-guide.md`.
  The developer does not label.
  Cheaper/faster models (e.g. Flash-Lite/Flash) for training labels. **Test labels: ONE vote, strong model (e.g. Gemini Pro / Flash if unavailable, or another agent); no
  second model, no agreement step (user, 11 Dec 2026).** Older test sets were built from two agreeing votes.
  Phone regions of the user's own screen MAY be labeled by agents; never other people's chats, never friends' collector data.
- **Gemini via Google Antigravity (user, 7 Dec 2026)** uses the user's subscription (not a pay-per-token API key);
  no per-image cost, but weekly quota is limited — spend it on the test set first.
  **Batch workflow (when handing off to another agent/session):** prepare (a) a folder of images and (b) a self-contained task `.md` file
  (instructions, the label schema from `docs/labeling-guide.md`, the exact output file name and jsonl format, which
  images to cover). The labeling agent writes the labels file; scripts then merge and check them.
  Keep each batch folder under `ml/out/` or `apps/android-spike/tools/build/` (gitignored), never in git.
- **Haiku subagents as labelers (user, 24 Dec 2026):** ~50 images per agent, ~4 minutes, at most 5 at once (this PC runs out of memory). Hide a few images with known answers in every
  part and compare the yes-rates with the teacher's score: made-up answers show there (some Gemini parts were made up). Ask only for facts: a "note your hardest call" field got one
  agent stopped by the model's reasoning-extraction safeguard. Task text: `ml/out/gemini_v6/haiku/TASK.md`.
  **Two Haiku votes are not independent** (25 Dec): of 27 regions that both moved out of level 2, 6 were wrong (small bare backs and bellies that both missed) and 9 unclear. Before a TEST row changes, the main session looks at it (contact sheets).
  Tiny people and faces go 9 to a contact sheet with one known picture (`ml/sheet_round.py`): a quarter of the tokens. Say in the prompt that a statue is not a person.
  **Haiku misses bare shoulders in crowds and in black-and-white pictures** (25 Dec: wrong in 6 of 9 where the teachers' reveal was >= .88, never below that): such a "no" becomes unknown (`build_hard.shoulders`).
  **Four single pictures to a sheet (`label_round.py make ... --grid`)** cost 2.5 times less, but Haiku found only 23 of 34 exposed controls there (all 34 modest ones right): for checking old labels against a second judge, not for new ones.
  Nude statues: the guide does not decide, the labelers answer both ways, so such pictures stay out; drawings and statues need `sheet_round.py --art`.
- **An attribute of a public dataset is not a guide label** (25 Dec 2026): a quarter of Fashionpedia's "level 2" rows were tunics, coats and leggings, 561 of its "women" clothes without anybody, 509 men. Before a new source goes in, let a linear model that never saw
  this source doubt it (`ml/audit_old.py doubt`) and look at 50 of the doubted ones. The teachers' own scores say nothing about rows they learned.
  Who made the wrong "exposed" labels (rows turned off + unclear, of all their "exposed" rows; only doubted ones were looked at, so these are the least): Fashionpedia's attributes 731 + 460 of 3,812 (nobody had looked at them: 8 of the 731 were
  ever seen by Claude), Gemini's older labels 232 + 80 of 1,590, Claude's votes 16 + 3 of 303, Open Images' verified labels 29 + 14 of 1,585. No source goes in again without this check (user, 25 Dec 2026).
- Fast-loop check after each batch; stop a source when it stops helping. **Never generate images with Gemini for data** (design art for the app is allowed, root `CLAUDE.md`).
  Gemini may refuse nude images: nudity labels come from Commons categories. Don't spend on more plain web crops.
- Gemini API prices (older batches): Flash ~$0.0017/image, Flash-Lite ~$0.0008/image. Two models disagree ~2% with the
  visible-skin prompt v2 (6% on feed/web crops: 64 of 1,086, dropped from the test unless a human label exists).

## ML process rules (learned the hard way). Follow them before any training run.
- **Decide on dev, report on test.** `EVAL_PART=dev` (default) for checkpoints, thresholds and ablations;
  `EVAL_PART=test` only for the final report before a big decision. Never pick anything on test.
- **Never train a student to find out whether a data or label change helps.** The student almost never
  beats its teacher. First run the fast loop on the PC (`ml/ablate.py`, `ml/teacher_heads.py`). Train a
  student only when the teacher improves beyond the 95% bootstrap interval (`exp0_eval.auc_ci`).
- **Every number gets a confidence interval.** With ~115 level-2 positives, AUC moves +-0.02-0.03 by chance.
  Compare models paired: `ml/eval_report.py`, `ml/vlm_eval.py`, `ml/paired_bootstrap.py`.
- **Error analysis before data collection.** Break results down per category/group (bikini vs nude,
  sleeveless vs t-shirt, men); aggregate AUC hides failures.
- **Small test sets lie.** 37 nude positives said we matched NudeNet; 169 + hard negatives said 0.71 vs 0.91.
- **A bigger teacher is not automatically better.** so400m heads lost to SigLIP-base because 7.5k "no person"
  negatives turned them into person detectors. Cap the weight of no-person negatives; compare on the same rows.
- **The bottleneck is trusted labels, not model size.** Cheap Gemini labels on hard cases are the best ROI.
- **Lessons of 21-22 Dec 2026 (locked v5, phone regions; details RESULTS.md):** the student-teacher gap on phone
  screens is a DATA-DOMAIN gap, not capacity (mv4m is no closer to ft8) and not fixed by a Teacher Assistant (f16 ~ f18).
  Real phone regions cut by the app's finder and soft-labeled by ft8 (`ml/phone_train_prep.py`) are what helped (f19:
  phone L2 FC at 95% recall 23.5 -> 18.1% vs f18; ft8 itself 7.7%). Next gains: more real-phone data and a better
  teacher, not student recipe tweaks. Warm start + 8 epochs (~75 min T4) is enough for a data change; 30 epochs plateau at ~21.
- **Judge L2 on the strong head at equal recall, and set the nude gate on dev at the operating point.** The
  `locked_test.py eval` paired number at L1 98% swings by +-10 pts between dev and test because a few tail nudes set the
  gate (0.005-0.009); compare models at a joint operating point tuned on dev (match the shipped model's L1/L2 recall).
- **Examine a model in the phone's arithmetic (float32), never only in the training's half precision** (24 Dec 2026): f30a, trained in bfloat16, had learned the rounded value of the letterbox's black,
  which is always the same constant. Its own exam looked right, the PC and the phone got a model that is half blind to wide photos. `ml/fix_black.py` repairs such weights; `train_long.py --black` prevents it.
- **A finite loss is not learning** (26 Dec 2026: f31 lost 6 GPU hours). In float16 the gradient scaler skips a step whose gradients are not finite and says nothing; `f.amax` under `torch.compile` gave such gradients at every step.
  Before a long run is called good its loss must have FALLEN against the first lines and against an earlier run's log, and the number of steps the optimizer took must be the number of steps. A test on a CPU says nothing about float16: `ml/kaggle_long/f31.py test` (10 minutes of a T4).
- NudeNet does not measure modesty (deep-V dress breast_covered 0.24, plain T-shirt 0.37): no thresholds fix that.

## Photo-cell map (`ml/cellmap.py`): lessons from 7-11 Dec 2026 (details and numbers: RESULTS.md)
- **v2 is a hard bar.** Wider nets (v3w), hard-negative synth + weighting (v4, v4h) and flat-cell weighting (v5f) all
  landed inside the noise of v2, even with the original clean screens. Don't expect a recipe tweak to beat it.
- **App-screen test since 13 Dec 2026: `--part mvtest`** (300 MobileViews screens, Antigravity boxes,
  `ml/out/gemini_cells_mv/labels_checked.jsonl`). Training skips them in `--extra`; never train on them.
  cellmap_mv saw their automatic boxes, so only runs without MobileViews in train before 13 Dec are clean there.
- **Compare against v2 only on clean real screens:** the web test (`ml/data/region_bench`, 370 photos) is the only
  intact real test. App screens in `app_bench` are now REBUILT copies: v2 scores ~+0.05-0.12 extra area on them, so
  app numbers there are biased and only fair between two models both trained on the same rebuilt screens.
- **Two maps on real screens: count needless covers by place, not by cut** (27 Dec 2026, `ml/map_real_use.py`): the teachers' answer on one photo flips when the cut moves by 20 px. And of the missed photos only those over 92 dp matter: smaller ones the app never checks.
- **Compare at equal misses, not at equal threshold** (models calibrate differently), and read 0-2 missed photos of
  370 as noise. The real gap between runs is usually 1-2 pts of extra area.
- **Do NOT train on the rebuilt screens** (`ml/ungrid_cells.py`): the model learns their blur and inpainted bands
  (17 vs 13 web misses at 0.2). Denoising or sharpening the rebuilt copies does not fix them. (Deleted 13 Dec 2026.)
- **Synth is required:** without `--synth` the model is clearly worse. `ml/out/cellmap_synth*` can be deleted by disk
  cleanups; regenerate `synth_1..4` with `ml/cellmap_synth.py ml/out/cellmap_synth 1000 --seed N --classic --preview 0`
  and check the train log says `synthetic screens: 4000` (an empty glob trains silently without synth).
- **Internet screens work, automatic boxes are the limit.** MobileViews (`ml/fetch_mobileviews.py`, MIT) gave 1,202
  screens of 607 apps and closed most of the gap; its view-tree boxes miss photos that are not image views and mark
  some graphics. A missed photo trains as "not photo", the most harmful label error. The MobileViews training screens
  were deleted on 13 Dec 2026 (user: too noisy; only the 300 checked test screens stay). Google Screen Annotation
  (Rico) has the same flaw (logos and icons as IMAGE). The real gain is recollected phone screens with agent boxes.
- View-tree filters that worked: image views >= 128 px, <= half the screen, >= 100 colours (the web rule's 40 let
  logos and background art through); image buttons and full-screen backgrounds to ignore, never to "not photo".
- MobileViews screens are robot-driven (many login/settings screens, few feeds): weight feed-like screens if
  feeds (Instagram, TikTok, YouTube) are the target.

## Kaggle (free T4)
- Accounts: `nitayke`, token in `~/.kaggle/access_token` (never print it). Second account `shvushon2` (the user's
  wife's, given 10 Dec 2026): token in `~/.kaggle/access_token_2`, used per command with
  `KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token_2)" ml/.venv/Scripts/kaggle ...` (never print it). It cannot read
  `nitayke`'s private datasets until they are shared with it (web UI) or re-uploaded under it. **Not usable for runs
  (10 Dec 2026): not phone-verified and verification failed, so its kernels have no internet and no GPU.**
  It holds private copies of `modesty-v8-state` (labels only) and `modesty-zone-labels`; nothing else.
- Data: `ml/kaggle_pack.py` output (public training data + the whole test set; feed crops allowed there as TEST only;
  raw dumps under `apps/.../tools/build` never leave the PC). Images ship as `img_XX.shard` files (old dataset `nitayke/modesty-train-data`, now
  `modesty-train-bin`, + `modesty-phone-synth`, `modesty-ft1-weights`); every kernel calls
  `kaggle_data.materialize()`, which unpacks them and fails fast if any test image is missing.
- Student job `nitayke/modesty-student-train` (`ml/kaggle_kernel/`, `kaggle kernels push -p .`; results:
  `kaggle kernels output nitayke/modesty-student-train -p ml/out/kaggle_out`). Free GPU is ~30 h/week: download
  data in a CPU-only session, run a big teacher ONCE on GPU and save its embeddings/soft labels as a Kaggle
  dataset, reuse them for every student run.
- At most 2 GPU sessions at once (a queued kernel holds a slot); at most 5 batch CPU sessions per account
  ("Maximum batch CPU session count of 5" on push). P100 is retired (use T4).
- `datasets status` says "ready" for the OLD version while a new one processes: wait for the new lastUpdated in
  `datasets list --mine` and check row counts in the kernel log. Then wait ~15 min more: a kernel started 3 min after
  lastUpdated changed crashed on a missing test image (files still unpacking).
- A QUEUED kernel can stay stuck for hours while new pushes start at once: ask the user to Stop Session (reCAPTCHA;
  the CLI has no cancel of a running kernel), then push under a new slug. **But `kaggle kernels push -t <seconds>` is a
  server-side time cap set at push** (tested 19 Dec 2026: RUNNING -> CANCEL_ACKNOWLEDGED after the cap): always push
  long or unattended kernels with `-t`. `kernels delete` on a running kernel is inconclusive (see `ml/OVERNIGHT.md`). With a nearly empty weekly quota a kernel waited ~10 h in
  QUEUED (28.6 of 30 h were used on 7 Dec; the reset time is unverified).
- A dataset version with ~33k loose files (`--dir-mode zip`) was only partly unpacked (half the files missing, upload
  reported success). **Kaggle auto-extracts uploaded `.tar` files** back into loose files (a 1.6 GB tar version sat in
  processing for 9 h, 3-4 Dec): hence the `.shard` names. A new private dataset of .shard files was ready in ~5 min.
- `kaggle datasets version -p a/b` fails on Windows for files it has not uploaded yet ("No such file" on its resume file): `cd` to the parent and pass the bare folder name.
- Always run a watchdog (Monitor) on dataset/kernel status with a heartbeat; never assume a push happened.
- **Never build a set (or reload a JSON) inside a list comprehension over ~190k rows** (`[r for r in keep if r['path'] not in set(json.load(...)['drop'])]`):
  the v8 stage 2 froze before `train args:` and burned 12 GPU hours with 0 epochs. Hoist it out of the loop (`kaggle_v8_all/run.py`).
  Check for `train args:` and the first epoch line within ~20 min of any kernel start.
  The same bug (zone-drop list reloaded per row) cost v7 ~9 GPU-h of setup; fixed in `ml/kaggle_kernel/run.py` (12 Dec),
  still present in the generated `ml/kaggle_v8_resume/*/run.py` (regenerate before reuse).
- **Live log of a running kernel: `kaggle kernels logs -f <owner>/<kernel>`** (CLI 2.2.5, found 24 Dec 2026): it prints everything so far and then follows, so
  run it under `timeout 45` and into a file. Without `-f` the log of a RUNNING kernel is empty. No need to ask the user for the Logs tab any more.
- **`kaggle quota` prints the hours left** (GPU and TPU, live: running sessions are already counted) and the refresh time (Saturday 00:00 UTC = 08:00 PC time).
- **There is a second free allowance: 20 TPU hours a week** (v5e-8, 8 chips), separate from the 30 GPU hours and never used before 24 Dec 2026. Metadata: `"enable_tpu": true,
  "machine_shape": "TpuV5E8"`. At most ONE batch TPU session at a time (a queued one counts; a second push fails with "Maximum batch TPU session count of 1").
  The image has Python 3.12, torch 2.8 + torch_xla 2.8, timm and transformers, and sets `TPU_PROCESS_ADDRESSES=local`: remove it before starting one process per chip.
  The machine (read from the first probe, 25 Dec): 224 CPU threads, 396 GB of memory, 8 chips; 112 image workers make 33,000 training views a second, so all picture changes belong on the CPUs. The first job waited most of a day in the queue.
  torch_xla only sets `TPU_PROCESS_ADDRESSES` when it is missing, so the image's `local` breaks `xla_multiprocessing` (that is why the first probe failed). `ml/kaggle_tpu_probe` measures speeds; it also runs small on a free CPU (`cpu/`).
  PyTorch/XLA is no longer developed and its online docs are gone (replaced by TorchTPU).
- Online teacher (ft7 on the student's augmented view, `train_student.py --teacher`, 12 Dec): ~30% of batch time on
  the T4, ~670 s per 60k epoch (precomputed labels: 565 s), no OOM at bs 96 with conv-medium.
- **Push with `ml/.venv/Scripts/python ml/kaggle_push.py SECONDS DIR...`** (27 Dec 2026): it checks every source before the push and compares what Kaggle attached after it.
- **Never download from thousands of sites in a Kaggle job** (27 Dec 2026): `modesty-web-p0` and `p1` (149,000 links of COYO-700M on 33,000 sites each) were both cancelled about five minutes after their start, just as the downloads began; neither the user
  nor this session did it, so it was probably Kaggle's own protection (not proven, no message). The small probe (4,480 links) went through. Do not push `ml/kaggle_web_fetch` parts again: the account holds everything we have. Take sets that hold the pictures themselves (one host).
- **Kernel chains:** a kernel that was cancelled **or ended with an error** is "not a valid kernel source": Kaggle leaves it out and still says "successfully pushed" (27 Dec 2026: the rest of f31 waited 1.6 h in the GPU queue without
  the checkpoint it had to go on from). `kernels output` does bring such a job's files, so they can go into a private dataset. Pass big intermediate files (labels, embeddings,
  `last.pt`) through a private dataset instead (`nitayke/modesty-v8-state`). `ml/kaggle_v8_resume/make_resume.py`
  (resume kernel, `--init last.pt` is a warm restart: optimizer, EMA and LR schedule restart) and `orchestrator.py`
  (watchdog that pushes a resume after a 9 h end) exist; the orchestrator's resume path was never tested end to end.
- **Teacher labeling on Kaggle CPU** (4 cores, `ml/kaggle_label_cpu_bench`, 10 Dec 2026): one fine-tuned SigLIP-base
  teacher, fp32, whole image = ~3 img/s (~9 h per 100k); whole + 4 corner tiles = 0.57 img/s (~49 h per 100k).
  Dynamic INT8 (`quantize_dynamic` on Linear) is only 1.3x faster and wrecks the scores (p99 abs diff 0.37): never use it for labels.
- The Qwen2.5-VL KV-cache shortcut in `ml/kaggle_vlm_label` fails (attention-mask size mismatch) and falls
  back to ~4 s/image per T4: 100 GPU-min gave ~2.9k labels. Gemini is cheaper per useful label.
- Kaggle CLI 2.x on Windows: run `datasets create` from inside the folder with `-p .`; needs `six`.

## Modal (paid GPU, $30 of free credit a month; user's OK of 24 Dec 2026 to use it instead of Kaggle)
- `ml/modal_train.py`; volume `my-eyes-data`; secret `kaggle-auth` exists there, so a function can pull Kaggle datasets by itself (this PC's uplink is slow). `modal billing summary` = what the month cost.
  Never go past the free credit; always set `timeout`. On 24 Dec about $9 were left until 1 January.
- Per hour: T4 $.54, L4 $.74, A10G $.99, L40S $1.99, A100-40GB $2.19, H100 $4.29, a CPU core $.047, a GiB of memory $.008.

## VAST (rented GPUs, paid by the user; his choice of 27 Dec 2026, to pay less than on Modal)
- Prepaid credit, no cost cap and no auto-destroy: every job needs its own time limit and `destroy instance` at the end. A stopped instance still pays for its disk. With a saved card a balance below zero is charged to it.
- RTX 4090 $.32-.80/h (27 Dec 2026); disk and traffic are extra and differ per host. `search offers`: `cpu_cores_effective` (our picture changes need many cores), `inet_down`, `datacenter=true`.
- CLI in its own environment (`ml/out/vast_venv`), key in `~/.config/vastai/vast_api_key` (written by the user, never print it).
- The training packs (52 GB with the teachers) lie on Kaggle; this PC's uplink is slow. No Kaggle token on a rented machine: free Kaggle CPU jobs send the packs to it with a key made for that machine only (`ml/vast/make_send.py`, 4 jobs, each its share, the teachers' part first).
- **Rent in North America** (28 Dec 2026): Kaggle's machines are there. To Germany the packs came at 40 MB a second, then 5, then under 1 (36 GB in two hours, $2 for nothing); to Washington state 150 MB a second, everything in 15 minutes. Test the speed with one job before anything else.
- `rsync` without `-t` sends every file again on a retry unless it gets `--size-only`. An ssh command that waits for `pgrep -f "x.py"` finds its own shell and never ends: ask for a file the job writes at its end (cost an hour of both GPUs).
- 2 x RTX 4090 for $1.08/h: a teacher learns 115-320 pictures a second (three epochs in 35 minutes); a phone model with three teachers answering online takes 330 ms a step of 512 views (30,000 steps in 2.8 h), on each GPU.
- **On a T4 the teachers are the bottleneck** (found 28 Dec): three of them need 2.7 s for 256 views, so f32 on Kaggle trained on each view about 9 times (1.65M fresh of 15.4M) and its distance on unseen phone regions did not fall in the whole run. On a 4090 a view is used 3 times (`--reuse 3`). Read `fresh` / `views` in the log of every run.

## Wikimedia Commons
- **At most 10 API requests a minute** (more = HTTP 429 with Retry-After), one at a time. `deepcat:"Tree" filetype:bitmap` with `generator=search` gives 50 photos with sizes and categories per request:
  far better than walking the category tree (`ml/kaggle_commons3`).
- **Pictures too: one download at a time, 1-4 s apart.** Since 25 Dec 2026 the picture server answers 429 with Retry-After 600 after ~100 quick ones and refuses everything while somebody keeps asking: wait as long as it says (`fetch` in `ml/kaggle_commons_art/template.py`).
- **Ask only for the standard widths** (20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840 px): since early 2026 every other width is refused after ~30 pictures (HTTP 429 for 10 minutes; 27 Dec 2026). Take 960 and make it smaller here.
- **A category is not a label** (25 Dec 2026): one in six photos under "nude men/women" of the second pull (`ext_commons2`) shows nobody nude (83 for sure: hikers without shoes, judo, boats) or is doubtful (145). `ml/build_fix.py` lists them.

## Export and PC facts
- onnx2tf downloads a pickled calibration `.npy` unless one exists in its cwd (`export_tflite.py` writes one):
  never enable `allow_pickle`.
- **onnx2tf turns torch's Hardsigmoid (MobileNetV3) into `RELU_0_TO_1`, which the GPU delegate does not run**
  (18 of 118 ops on the GPU, 35 ms vs 11 ms per region). `export_tflite.py` rewrites the activations with ReLU6
  and fails if `RELU_0_TO_1` remains. Check any new model with `apps/android-spike/tools/bench_phone.sh`.
- After every student: **`bash ml/judge_student.sh NAME WEIGHTS OUTDIR`** does the whole chain below (28 minutes, 27 Dec 2026). `ml/mix_head.py` (nudity + a bit of reveal; not when the teachers were mixed already, `nude_mix`), `ml/head_feats.py` + `ml/refit_head.py` (level 3 fitted on our labels of phone regions, then level 2 on these and the labeled hard pictures, `--also`), then the thresholds. No training, minutes on this PC (RESULTS.md, 24 and 25 Dec 2026).
- **`/improve` (28 Dec 2026, `.claude/skills/improve/SKILL.md`): one round from the user's reports to a judged model.** `ml/improve/round.py` (reports, who is to blame, one-page brief, paired verdict), `ml/improve/train.py` (rents a machine or uses Kaggle,
  stops a run that does not learn, destroys the machine, judges), `ml/improve/LESSONS.md` (what was tried already: read it before proposing a training), `ml/improve/rounds.jsonl` (what every round decided). A new app version goes into `THEN` in `round.py`.
- App thresholds are written next to the model: `ml/calibrate_app.py NEW --compare OLD --write` -> `assets/modesty_320.json` (three levels x three sensitivities, the same rule as
  `ModestyThresholds.coverKind`; `ml/calibrate.py` is the older one-threshold version).
- **Git Bash's `ps -ef` shows no arguments**, so `ps -ef | grep my_script | kill` finds nothing and the old copy goes on (25 Dec 2026: three copies of one queue ran side by side and ate the memory).
  Find a script with PowerShell: `Get-CimInstance Win32_Process | ? CommandLine -match 'my_script'`, then `Stop-Process -Id`.
- ML on this PC: no CUDA; SigLIP-base embeds ~5 img/s; use Kaggle for heavy work. Disk is tight (~20GB):
  store images at max side 512, delete archives after extraction.
- transformers 5: image/text features return an object, use `.pooler_output`; SigLIP text needs
  `padding="max_length"`.
- A 64-bit dHash is useless for train/test leak checks: plain-background studio photos collide (1,192 false
  "copies"). `ml/test_leak.py` confirms with a 256-bit dHash + 8x8 colour.
