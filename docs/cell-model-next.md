# Photo-cell map model: status and next steps

Written 7 Dec 2026, during the first training run (`ml/cellmap.py`, output `ml/out/cellmap_v1`). This file keeps
the open recommendations so they are not lost between sessions. Results go to `ml/RESULTS.md` once measured.

## What exists (7 Dec)

- `ml/cellmap.py`: CellNet, a fully convolutional model, ~13k params, ~34.5M MACs per 1080 x 2460 screen.
  Input = every 8th screen pixel (the samples PhotoRegions already reads), output = one logit per 32 px cell,
  2 channels (photo, avatar). ReLU6 and plain/depthwise convs only (GPU delegate friendly).
- Data: train = `app_bench/cells` (576 screens, 30 apps) minus dev apps + `region_bench_web2` (392 web screens)
  minus ~15% dev URLs. Dev = instagram, tubi, ebay, whatsapp, google_news, ynet + dev URLs. Test =
  `app_bench/cells_test` (YouTube, Netflix, Temu, Telegram; 66 screens) + `region_bench` (410 web screens,
  no URL overlap with web2). Phone screens never leave the PC.
- Eval: per cell (recall, false-cell rate, AUC, 95% bootstrap CI over screens) and per photo (share of its cells
  found; "missed" = < 10% found, listed by name), against PhotoRegions regions rasterized to the same cells.
  Thresholds are chosen on dev only (97% / 99% cell recall, and "no-miss" = highest threshold that misses no
  dev photo).

## Acceptance criteria before it replaces isPhotoCell (proposed)

Cell AUC is not the product criterion. The model ships only if, on test:
1. No missed photo that PhotoRegions finds today, and no missed photo >= 200 px on both sides (misses on
   tiny or mostly cut-off photos are reviewed one by one; see memory "tiny UI-like misses are OK").
2. Region-level result through PhotoRegions (boxes + splitting fed by the model's mask) at least as good as
   today on `region_bench` metrics (good IoU, content covered, merged, split) and less extra area on app screens.
3. < 10 ms per screen on the Redmi 13 (user, 7 Dec 2026), measured with `tools/bench_phone.sh`.
4. The test set is small (66 app screens, 4 apps): report CIs; grow it before a final decision.

## Next steps for the cell model (in order)

1. ~~v1 test eval~~ done 7 Dec (`ml/RESULTS.md` "Photo-cell map v1"): better than PhotoRegions on web (half the
   misses at a similar false rate), tied on apps; dark-mode screens light up at high-recall thresholds. Next:
   dark-mode negatives (more dark app screens / synthetic dark UI), drawn avatars, and look at `draw_test/`.
2. Feed the model's mask into PhotoRegions (replace `isPhotoCell` / soft cells, keep regions + split) and run
   `region_bench.py eval` and the app-screen group: the per-cell numbers do not show merges/splits.
2b. Recall-first options (user, 7 Dec: "I don't want to miss photos"), in this order:
   - Union (OR) of the model's mask and the colour rules: never misses a photo the rules find today; measure the
     extra covered area it costs. No training needed.
   - Photo-level loss: besides per-cell BCE, a multiple-instance term per labeled photo (e.g. BCE on the max or
     top-k mean of its cells) so missing a whole small photo costs more than a few edge cells.
   - Hard-example mining: score the train set, upweight photos with a low share of found cells.
3. Export to TFLite (check no `RELU_0_TO_1`, all ops on the GPU), measure on the phone. If > 10 ms: narrower
   (32 ch) or fewer residual blocks; measure the accuracy cost on dev.
4. Seeds / variance: dev numbers jumped between epochs (fp@97 0.27-0.65); run 2 seeds before trusting small
   differences; consider EMA weights and a lower max LR.
5. Synthetic screens (brief section 3.1): real public photos pasted into generated UIs (chat bubbles, doodle
   wallpapers, reaction rows, 0-4 px grids, dark mode), exact labels for free, tens of thousands. Can run on
   Kaggle (public data only). Then train on 150 / 300 / 600 real screens to see if more real labels still help.
6. Grow the real test set to the 150 screens of the brief (Temu has 1 screen, Telegram 6).
6b. Test-set gap (7 Dec): the app test set has almost no white-background product photos (Temu: 5 screens), the
   case where the first labeler wrongly used "ignore" in train. Add shop screens (Temu, SHEIN, AliExpress search
   grids, clothing) to `cells_test` before any decision that depends on shop recall.
7. Label audit notes (sample of 18, 7 Dec): boxes are good; borderline cases seen: a small video-message
   thumbnail in a Telegram bubble left unlabeled, drawn Netflix profile avatars unlabeled. GUI-Odyssey screens
   (most of train) are upscaled from other devices: check the dataset licence before any shipped use, and check
   that the model does not do worse on native Redmi screens than on GUI-Odyssey ones.

## Recommendations for the modesty classifier's training data (audit, 7 Dec)

Roughly half the student's training samples contain UI: layout rows (~40k of ~200k: phone_synth 20k,
ext_nude_synth 6k, synth_misalign 5k, synth_neg 3k, ext_web4 + web_train ~5.3k, zones_claude2 454), upweighted
to ~25% of samples, plus `fake_screen` / `fake_ui_positive` on 37% of clean rows.
1. `fake_screen` is crude (flat bars, bitmap font, a coloured dot) and runs on ~1/4 of all samples; it may be part
   of v7 over-learning "UI => not revealing". Once the cell map works, replace it with crops that the real
   pipeline produces (cell map + PhotoRegions run on synthetic phone screens), or cut it to 5-10%.
2. Margins: `fake_screen` adds 10-55% top/bottom margin; the cell map's crop error is up to ~32 px per side.
   Match the augmentation to the measured crop error of the pipeline that ships.
3. Whole-screen layouts with a small photo (ext_web4 / web_train, 432 x 960, upweighted 2x) matter only for the
   fallback "no region found but the screen looks photographic" (CLAUDE.md step 5); revisit their weight then.
4. Keep the rule: never train on one splitter's exact crops; test sets keep full screens + boxes and derive crops
   with a re-runnable script. Re-derive the classifier's test crops from the pipeline that ships.
5. Judge any of these changes on the teacher fast loop first (ML process rules), not by training a student.

## Update 7 Dec 2026 (evening): extra area explained
Width (v3w), hard-negative synth and hard-negative weighting (v4, v4h) did not change the extra area. Error analysis
(`ml/cellmap_extra.py`, numbers in `ml/RESULTS.md`): the 32 px grid costs only ~3%; the cell-recall threshold
(0.018) lights up cookie banners, popups and text. A region-level threshold of 0.2 halves the extra area and misses
no photo of a person on dev or test (misses: text-only book covers, cartoon Netflix profile icons, a cut strip).
Next: train with flat cells inside photos at weight 0, then choose the threshold by photos found on dev.

## Update 9-10 Dec 2026: photo kinds (stickers, shapes, rotated, overlap) - in progress
Goal (user): the cell map must not miss any kind of photo. Work so far, all on the PC, no Gemini:
- `ml/cellmap_types.py`: automatic kind tags per labeled photo (size, rect / rounded / circle / frameless, dark,
  white_bg, cut, overlap, avatar). Real test gaps found: test apps have 0 circles, 0 overlaps, 5 white-background
  photos (160 photos, 4 apps). Big real circles (Instagram / WhatsApp profiles, stories) still need phone screens.
- `ml/cutouts.py`: person cut-outs with rembg's u2net_human_seg ONNX (`ml/out/models/rembg/`, training data only,
  never shipped). Stopped at 855 train + 172 test cut-outs (enough; test = held-out sixth of the sources).
- `ml/cellmap_synth.py --mix shapes [--part test]`: frameless person stickers (outline / shadow), big circles,
  hexagon / arch / blob / heart / diagonal shapes, rotated photos, polaroids, collages, stacked cards, profile
  headers with an avatar over the cover, people cut out on banners, models on white tiles. Labels = exact shape;
  `inst` + `tags` per photo. Generated: `ml/out/cellmap_synth2/synth_9..12.npz` (4,000 train) and
  `ml/out/cellmap_synth2_test/synth_20.npz` (1,000 test, people never in train).
- `ml/cellmap.py kinds`: recall per kind on synthetic (`--synth`) or real test screens (no `--synth`; counts only
  content cells, web rects must be photographic). Logs: `ml/out/cellmap_kinds_synth_v2v4.log`,
  `ml/out/cellmap_v2_kinds_real.log`.
- Baseline v2 @0.2 on the 1,000 synthetic test screens: 1.8% of 6,649 photos missed (< 10% of cells). Stickers 0.7%,
  rotated / collage / stacked ~0%, big circles 1.5%, white_bg 3.8%, small round category photos 4.2%, hexagon 4.8%,
  blob 5.9%, heart 8.8%. v4 is not better. Real test: no proven model miss; the web "misses" checked were photos
  hidden under cookie dialogs (SoundCloud, HELLO!) or an "Access Denied" page (DOM label noise).
- `ml/region_bench_kinds.py`: new web test pages (test only, domains of train lists refused) with DOM kinds and a
  hide-images-and-rescreenshot visibility check. The recapture with that check was stopped halfway and its folder
  deleted: rerun `collect ml/data/region_bench_kinds --screens 3`.

Next (in order):
1. Train v6: `ml/cellmap.py train ml/out/cellmap_v6 --epochs 30 --synth "ml/out/cellmap_synth/synth_1.npz,ml/out/cellmap_synth/synth_2.npz,ml/out/cellmap_synth/synth_5.npz,ml/out/cellmap_synth/synth_6.npz,ml/out/cellmap_synth2/synth_*.npz"`
   (8,000 synth like v4, half new; ~1 h on the CPU; RAM is tight, 7.4 GB).
2. Compare v6 vs v2: `kinds --synth ml/out/cellmap_synth2_test/synth_20.npz --thr 0.2,0.4`, real `kinds`, and the
   dev region sweep (misses / extra area) as in RESULTS. Adopt only if dev apps do not lose.
3. Real phone screens for big circles / stories / stickers in chats when the phone is available (Gemini labels).
