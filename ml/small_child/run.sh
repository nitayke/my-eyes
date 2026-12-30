#!/usr/bin/env bash
# Fits the small-child output again for a new main model (its features are others): MODEL=/abs/f36.pt bash ml/small_child/run.sh WORKDIR     (about 15 minutes on 4 cores)
# WORKDIR holds: neg_phone.npz and neg_hard.npz (the same MODEL's features `h` of the phone and hard training pictures, as ml/out/f34/feats_f34m/{phone,hard}.npz; without them massage pictures pass),
# ff/ (FairFace, 0.25 margin, CC BY 4.0; Kaggle thezinh26/fairface-img-margin025), lab/ (its label files; Kaggle alexstvn/fairface-labels), bf/blaze_face_full_range.tflite (MediaPipe),
# oi/sel.json (the picture list; in the project files under small-child/, or select_oi.py), looks/ (any pictures, for the check of export.py), app/modesty_320.tflite (the export of the same MODEL without this output).
set -euo pipefail
: "${MODEL:?absolute path of the .pt file}"
here=$(cd "$(dirname "$0")" && pwd); py=${PYTHON:-python}; cd "$1"; mkdir -p cuts out; export MODEL
[ -f cuts/val_x.npy ] || $py "$here/prep.py" ff lab bf/blaze_face_full_range.tflite cuts
$py "$here/feats.py"
for k in "child 9999" "adult_bare 9999" "adult 4500" "both 1300"; do $py "$here/oi_feats.py" $k; done
$py "$here/fit.py" cv
$py "$here/fit.py" go
$py -c "import numpy as np; np.save('oi/calibration_image_sample_data_20x128x128x3_float32.npy', np.random.default_rng(0).random((20, 128, 128, 3), dtype='f4'))"
$py "$here/export.py"
