#!/usr/bin/env bash
# On-phone speed of every .tflite in a folder (photo-cell map variants from ml/cellmap_export.py):
# GPU delegate, XNNPACK 4 threads, plain CPU 4 threads. Speed only, no accuracy.
# Needs TFLite's prebuilt benchmark_model (android_aarch64) at tools/build/benchmark_model.
# Usage (from the repo root): apps/android-spike/tools/bench_cellmap.sh <dir with .tflite> [adb serial] [runs]
# Results: <dir>/results.tsv (ms per screen).
set -u
export MSYS_NO_PATHCONV=1
DIR=$1; SERIAL=${2:-}; RUNS=${3:-100}
A="${LOCALAPPDATA:-}/Android/Sdk/platform-tools/adb.exe"; [ -x "$A" ] || A=adb
S=(); [ -n "$SERIAL" ] && S=(-s "$SERIAL")
BIN="$(dirname "$0")/build/benchmark_model"
D=/data/local/tmp/bench_cellmap
[ -f "$BIN" ] || { echo "missing $BIN"; exit 1; }
WDIR=$(cd "$DIR" && { pwd -W 2>/dev/null || pwd; })
"$A" "${S[@]}" shell mkdir -p $D
"$A" "${S[@]}" push "$BIN" $D/benchmark_model >/dev/null && "$A" "${S[@]}" shell chmod 755 $D/benchmark_model
R="$DIR/results.tsv"
printf "model\tbackend\tms\n" > "$R"
for f in "$WDIR"/*.tflite; do
  m=$(basename "$f" .tflite)
  "$A" "${S[@]}" push "$f" $D/ >/dev/null
  for be in gpu xnn4 cpu4; do
    flags="--num_runs=$RUNS --warmup_runs=10"
    case $be in
      gpu) flags="$flags --use_gpu=true --gpu_precision_loss_allowed=true" ;;
      xnn4) flags="$flags --num_threads=4 --use_xnnpack=true" ;;
      cpu4) flags="$flags --num_threads=4 --use_xnnpack=false" ;;
    esac
    "$A" "${S[@]}" shell "$D/benchmark_model --graph=$D/$m.tflite $flags" > "$DIR/${m}_$be.log" 2>&1
    us=$(grep -o 'Inference (avg): [0-9.e+]*' "$DIR/${m}_$be.log" | tail -1 | awk '{print $3}')
    ms=$([ -n "$us" ] && awk -v u="$us" 'BEGIN{printf "%.2f", u/1000}' || echo NA)
    printf "%s\t%s\t%s\n" "$m" "$be" "$ms" | tee -a "$R"
  done
done
"$A" "${S[@]}" shell rm -rf $D
echo "done: $R"
