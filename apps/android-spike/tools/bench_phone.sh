#!/usr/bin/env bash
# On-phone speed of the classifier variants from ml/bench_export.py (batch 1/4/9, 224px, INT8),
# on GPU and CPU, alone and with GPU + CPU running at the same time. Speed only, no accuracy.
# Needs TFLite's prebuilt benchmark_model (android_aarch64) at tools/build/benchmark_model.
# Usage (from apps/android-spike): tools/bench_phone.sh [adb serial] [runs]
# Results: tools/build/bench/results.tsv (per call and per image, ms).
set -u
export MSYS_NO_PATHCONV=1
SERIAL=${1:-}; RUNS=${2:-40}
A="${LOCALAPPDATA:-}/Android/Sdk/platform-tools/adb.exe"; [ -x "$A" ] || A=adb
S=(); [ -n "$SERIAL" ] && S=(-s "$SERIAL")
ROOT=$(cd "$(dirname "$0")/../../.." && { pwd -W 2>/dev/null || pwd; })   # C:/... for adb.exe (no path conversion)
MODELS="$ROOT/${BENCH_MODELS:-ml/out/bench}"
BIN="$(dirname "$0")/build/benchmark_model"
OUT="$(dirname "$0")/build/$(basename "${BENCH_MODELS:-bench}")"; mkdir -p "$OUT"
D=/data/local/tmp/bench
[ -f "$BIN" ] || { echo "missing $BIN"; exit 1; }
"$A" "${S[@]}" shell mkdir -p $D
"$A" "${S[@]}" push "$BIN" $D/benchmark_model >/dev/null && "$A" "${S[@]}" shell chmod 755 $D/benchmark_model
for m in "$MODELS"/*.tflite; do "$A" "${S[@]}" push "$m" $D/ >/dev/null; done

# Runs one benchmark on the phone; prints the average inference time in ms.
bench() {  # model backend [log name]
  local m=$1 be=$2 log=${3:-$1_$2}
  local flags="--num_runs=$RUNS --warmup_runs=5"
  case $be in
    gpu) flags="$flags --use_gpu=true --gpu_precision_loss_allowed=true" ;;
    cpu4) flags="$flags --num_threads=4 --use_xnnpack=false" ;;   # what the app falls back to
    xnn4) flags="$flags --num_threads=4 --use_xnnpack=true" ;;
  esac
  "$A" "${S[@]}" shell "$D/benchmark_model --graph=$D/$m.tflite $flags" > "$OUT/$log.log" 2>&1
  # "Inference timings in us: Init: X, First inference: Y, Warmup (avg): Z, Inference (avg): W"
  local us; us=$(grep -o 'Inference (avg): [0-9.e+]*' "$OUT/$log.log" | tail -1 | awk '{print $3}')
  if grep -qiE 'fail|error|fallback' "$OUT/$log.log" && [ "$be" = gpu ]; then
    echo "  (gpu warnings in $log.log: $(grep -iE 'fail|error|fallback' "$OUT/$log.log" | head -1))" >&2
  fi
  [ -n "$us" ] && awk -v u="$us" 'BEGIN{printf "%.1f", u/1000}' || echo NA
}

R="$OUT/results.tsv"
printf "model\tbackend\tbatch\tms_per_call\tms_per_image\n" > "$R"
row() {  # model backend batch
  local ms; ms=$(bench "$1" "$2")
  local per; per=$( [ "$ms" = NA ] && echo NA || awk -v a="$ms" -v b="$3" 'BEGIN{printf "%.1f", a/b}')
  printf "%s\t%s\t%s\t%s\t%s\n" "$1" "$2" "$3" "$ms" "$per" | tee -a "$R"
}
"$A" "${S[@]}" shell dumpsys battery | grep -E 'temperature|level' | tr -s ' ' > "$OUT/battery_before.txt"
# BENCH_QUICK=1: only the ReLU6 exports by input size (320/448/512, batch 9 at 320) on GPU and XNNPACK.
if [ -n "${BENCH_QUICK:-}" ]; then
  for be in gpu xnn4; do
    row b1_320_f32_r6 $be 1; row b9_320_f32_r6 $be 9; row b1_448_f32_r6 $be 1; row b1_512_f32_r6 $be 1
  done
  "$A" "${S[@]}" shell rm -rf $D
  echo "done: $R"; exit 0
fi
# _r6: hardsigmoid/hardswish written with ReLU6 (ml/bench_export.py relu6_acts); the plain export
# has RELU_0_TO_1, which the GPU delegate does not run (18 of 118 ops on the GPU).
for v in "" _r6; do
  for be in gpu cpu4 xnn4; do
    row b1_320_f32$v $be 1; row b4_320_f32$v $be 4; row b9_320_f32$v $be 9; row b1_224_f32$v $be 1
  done
  row b1_320_int8$v cpu4 1; row b1_320_int8$v xnn4 1; row b1_320_int8$v gpu 1
done

# GPU and CPU at the same time (the "two interpreters" idea): each side's time while the other runs.
echo "parallel: gpu b1_320_f32_r6 + xnn4 b1_320_f32_r6 at once" | tee -a "$R"
bench b1_320_f32_r6 gpu par_gpu > "$OUT/par_gpu.ms" &
bench b1_320_f32_r6 xnn4 par_cpu > "$OUT/par_cpu.ms"
wait
printf "par\tgpu\t1\t%s\t\npar\txnn4\t1\t%s\t\n" "$(cat "$OUT/par_gpu.ms")" "$(cat "$OUT/par_cpu.ms")" | tee -a "$R"
"$A" "${S[@]}" shell dumpsys battery | grep -E 'temperature|level' | tr -s ' ' > "$OUT/battery_after.txt"
"$A" "${S[@]}" shell rm -rf $D
echo "done: $R"
