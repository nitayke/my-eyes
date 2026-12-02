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
