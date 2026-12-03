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
