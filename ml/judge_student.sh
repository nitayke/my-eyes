#!/bin/bash
# The whole judging chain of a phone model that comes out of the long training, against the model in the app (27 Dec 2026). About 28 minutes on this PC, one heavy job at a time.
#   bash ml/judge_student.sh NAME WEIGHTS.pt OUTDIR [REFERENCE=f31v9h=ml/out/f31/f31v9h.pt@ml/out/f31/f31v9h.json]
# 1. features of the last layer (locked test, both views; labeled phone regions; labeled hard pictures)  2. last layer fitted on our labels: level 3, then level 2
# 3. thresholds, and the honest numbers (five folds)  4. the user's own screens and reports. The model's teachers must have been mixed already (nude_mix): no ml/mix_head.py here.
# Since 28 Dec 2026 the last layer is fitted under guide v9 (GUIDE, and the hard pictures with their zones).
# Writes OUTDIR/NAME.pt (weights), NAME.json (thresholds for the app), judge_NAME.txt (everything it printed). Run again: finished parts are not repeated.
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 GUIDE=v9; P=ml/.venv/Scripts/python; N=$1; W=$2; D=$3; F=$D/feats_$N; R=${4:-f31v9h=ml/out/f31/f31v9h.pt@ml/out/f31/f31v9h.json}
[ -f "$W" ] || { echo "no weights: $W"; exit 1; }; mkdir -p "$F"; T=$D/judge_$N.txt; : > "$T"
part() { [ -f "$F/$1.npz" ] || nice -n 5 $P -u ml/head_feats.py "$W" "$F" "$2" 2>&1 | tail -1; }
{
  part locked locked; part locked_inner12 locked:0.12; part phone phone=ml/out/auto/list_phone_rows.json; part hard hard=ml/out/auto/list_hard_all_v9.json; date +%H:%M
  echo "== level 3 on our labels"; $P ml/refit_head.py "$W" "$D/${N}_l3.pt" "$F" || exit 1
  echo "== level 2 on our labels"; $P ml/refit_head.py "$D/${N}_l3.pt" "$D/$N.pt" "$F" --targets t_strong --also hard.npz=ml/out/auto/list_hard_all_v9.json || exit 1
  echo "== five folds"; nice -n 5 $P ml/calibrate_app.py "$N" --look --folds
  echo "== thresholds for the app"; nice -n 5 $P ml/calibrate_app.py "$N" --look --write "$D/$N.json" | tail -1
  echo "== real use and reports"; nice -n 5 $P ml/real_use.py --app "$R" "$N=$D/$N.pt@$D/$N.json"; date +%H:%M
} 2>&1 | tee -a "$T" | cut -c1-240
