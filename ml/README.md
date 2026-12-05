# ml/ – modesty / exposure-scale classifier

Plan: [docs/ml-modesty-plan.md](../docs/ml-modesty-plan.md). Everything under `ml/out/` and
`ml/data/` is gitignored: it contains crops of the developer's own screen or downloaded datasets.

## Setup (Windows, Git Bash, no GPU needed)

```bash
py -3.12 -m venv ml/.venv
ml/.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
ml/.venv/Scripts/python -m pip install "transformers>=4.45" sentencepiece protobuf pillow numpy
```

## Stage 0: zero-shot feasibility (plan section 5)

```bash
ml/.venv/Scripts/python ml/exp0_zero_shot.py "apps/android-spike/tools/build/exp/ig*/*"
# open ml/out/exp0/label.html, pick the women/men class for every photo region,
# save labels.json into ml/out/exp0/
ml/.venv/Scripts/python ml/exp0_eval.py
```

- `exp0_zero_shot.py` makes body crops (same geometry as `Rules.bodyFromFace`) and region crops
  from stored dumps, scores them with SigLIP prompts, and writes `sheet.html`, `label.html`,
  results and embeddings. Runs on the PC only; nothing is uploaded.
- `exp0_eval.py` reports ROC AUC per filter threshold (women >= casual / revealing / nude, men >=
  partial) for the zero-shot class prompts and for a leave-one-out linear probe on the embeddings.
  With random labels it gives about 0.5 (±0.25 on classes with ~10 examples), as it should.

## Stage 0b: public images labeled by Gemini (no manual labels)

```bash
ml/.venv/Scripts/python -m pip install torchvision --index-url https://download.pytorch.org/whl/cpu
ml/.venv/Scripts/python -I ml/fetch_sources.py --per-bucket 80
ml/.venv/Scripts/python -I ml/label_gemini.py ml/data/openimages/img --out ml/data/openimages/labels_gemini.jsonl
ml/.venv/Scripts/python ml/exp0_public.py
```

- `label_gemini.py` reads `GEMINI_API_KEY` from the environment. Only public images go to Gemini,
  never phone screenshots or dumps. Labels are cached per image; images with minors are marked `drop`.
- Open Images class list and validation labels go to `ml/data/openimages/meta/` (download them from
  `storage.googleapis.com/openimages/v7/`: `oidv7-class-descriptions.csv`,
  `oidv7-val-annotations-human-imagelabels.csv`).

## Stage 1 pipeline (CLAUDE.md "Training pipeline" has the full picture)

```bash
# data (public only), once
ml/.venv/Scripts/python -I ml/extract_fashionpedia.py
ml/.venv/Scripts/python -I ml/build_openimages.py
ml/.venv/Scripts/python -I ml/build_oi_boxes.py
ml/.venv/Scripts/python -I ml/fetch_negatives.py 1500
ml/.venv/Scripts/python -I ml/fetch_men.py 3000 300
ml/.venv/Scripts/python -I ml/fetch_commons.py 700
ml/.venv/Scripts/python ml/web_shots.py ml/web_urls_train.txt ml/data/web_train/img --screens 15
# teacher -> soft labels (optional: teacher.py pick N + label_gemini.py with Flash-Lite)
ml/.venv/Scripts/python ml/teacher.py embed
ml/.venv/Scripts/python ml/teacher.py fit
# student, eval, export
ml/.venv/Scripts/python ml/train_student.py --arch small --epochs 8 --max-per-epoch 14000 --out ml/out/student_v2
ml/.venv/Scripts/python ml/calibrate.py ml/out/student_v2/best.pt small
ml/.venv/Scripts/python ml/export_tflite.py onnx ml/out/student_v2/best.pt small
apps/android-spike/.venv-convert/Scripts/python ml/export_tflite.py tflite
# GPU on Kaggle: pack, upload from inside the folder, push the job
ml/.venv/Scripts/python ml/kaggle_pack.py
```
Extra packages beyond stage 0: `torchvision onnx playwright kaggle six` (+ `playwright install chromium`).

## Evaluation hygiene (3 Dec 2026)

```bash
# every decision (checkpoint, thresholds, ablations) on the DEV part; the default
ml/.venv/Scripts/python ml/ablate.py
# final reports only, on the locked TEST part
EVAL_PART=test ml/.venv/Scripts/python ml/eval_report.py v4=ml/out/student_v4/best.pt
# thresholds for the app, written next to the model (assets/modesty_320.json -> ModestyThresholds.kt)
ml/.venv/Scripts/python ml/calibrate.py ml/out/student_v4/best.pt small --write
# training rows that copy a test photo or its Commons photo series -> ml/out/test_leak.json (build() drops them)
ml/.venv/Scripts/python ml/test_leak.py
ml/.venv/Scripts/python ml/ablate.py leaked      # did the leak inflate the numbers?
# human review of the Gemini test labels (disagreements + a random agreed sample), local page
ml/.venv/Scripts/python ml/make_review.py        # -> ml/out/review/review.html; save -> ml/data/human_labels.json
ml/.venv/Scripts/python ml/make_review.py --report
```

- `dataset.part_of` splits every evaluation set in two by group (one phone screen, one web page, or one
  Commons photo series), so near-copies never sit on both sides. `EVAL_PART=dev|test|all` picks the part;
  results logged before 3 Dec 2026 used `all`.
- `train_student.py` picks `best.pt` on dev and only logs the test part (`test_*` columns).
- Human labels (`ml/data/human_labels.json`) override Gemini in `feed_test()`, including rows the two
  models disagree on (otherwise dropped).

## Nudity in phone layouts: region or model

```bash
ml/.venv/Scripts/python ml/region_miss.py ml/out/student_v6z/out/best.pt@large --part dev [--no-subtiles]
ml/.venv/Scripts/python ml/region_miss.py --report ml/out/region_miss/results_dev.jsonl
```

Rebuilds the true photo box of every `nude_screen_test` layout, then scores whole layout / app pipeline
(PhotoRegions + corner tiles) / true box / clean photo, reports region quality per layout and attributes
each app-mode miss to model, size or region. Results: RESULTS.md "Nudity in phone layouts: region or model?".
