#!/usr/bin/env bash
# One scroll-cost run on the phone: sets the spike's experiment knobs (Exp.kt: exp.txt, e.g. "prio=0 threads=2"),
# restarts the service, scrolls an app's feed with 25 swipes and prints per-region model time, latency and jank.
# Usage (from apps/android-spike): tools/scroll_ab.sh <label> "<exp knobs or empty>" [package] [adb serial]
# Sideways (a carousel that is on the screen when the app opens): SIDE=<y of the row> swipes along it, two to the left and one back;
# compare "" with "slide=0", and count `sideways: ... ride=true` in the log.
# Output: tools/build/scroll_ab/<label>.log (logcat FilterSpike) + one summary line (also appended to summary.tsv).
set -u
export MSYS_NO_PATHCONV=1
LABEL=$1; EXP=${2:-}; PKG=${3:-com.facebook.katana}; SER=${4:-}; URL=${5:-}   # URL: open it in PKG instead of the launcher
A="${LOCALAPPDATA:-}/Android/Sdk/platform-tools/adb.exe"; [ -x "$A" ] || A=adb
S=(); [ -n "$SER" ] && S=(-s "$SER")
OUT="$(dirname "$0")/build/scroll_ab"; mkdir -p "$OUT"
SVC=app.filterspike/app.filterspike.FilterService
F=/storage/emulated/0/Android/data/app.filterspike/files/exp.txt
"$A" "${S[@]}" shell "echo '$EXP' > $F"
"$A" "${S[@]}" shell "am force-stop app.filterspike; settings put secure enabled_accessibility_services ''; sleep 1; settings put secure enabled_accessibility_services $SVC; settings put secure accessibility_enabled 1"
sleep 6
"$A" "${S[@]}" shell "dumpsys accessibility | grep -c 'Bound services:{Service\[label=Filter'" | grep -q 1 || { echo "service not bound"; exit 1; }
if [ -n "$URL" ]; then "$A" "${S[@]}" shell "am force-stop $PKG; am start -a android.intent.action.VIEW -d '$URL' -p $PKG" >/dev/null 2>&1
else "$A" "${S[@]}" shell "am force-stop $PKG; monkey -p $PKG -c android.intent.category.LAUNCHER 1" >/dev/null 2>&1; fi; sleep 9
"$A" "${S[@]}" shell "dumpsys gfxinfo $PKG reset" >/dev/null 2>&1
"$A" "${S[@]}" logcat -c
for i in $(seq 1 25); do
  W="540 1800 540 900 450"
  if [ -n "${SIDE:-}" ]; then W="900 $SIDE 250 $SIDE 450"; [ $((i % 3)) = 0 ] && W="250 $SIDE 900 $SIDE 450"; fi
  "$A" "${S[@]}" shell "input swipe $W"; sleep 2
done
sleep 3
"$A" "${S[@]}" logcat -d -s FilterSpike > "$OUT/$LABEL.log" 2>&1
"$A" "${S[@]}" shell "dumpsys gfxinfo $PKG" | grep -E "Total frames rendered|Janky frames" | tr '\n' ' ' > "$OUT/$LABEL.jank"
"$A" "${S[@]}" shell "input keyevent KEYCODE_HOME"
# Some apps (seen 20 Dec 2026 with YouTube/TikTok/Facebook) switch auto-rotate on: the phone must stay portrait and locked.
"$A" "${S[@]}" shell "settings put system accelerometer_rotation 0; settings put system user_rotation 0"
python "$(dirname "$0")/scroll_ab_summary.py" "$LABEL" "$EXP" "$OUT/$LABEL.log" "$OUT/$LABEL.jank" | tee -a "$OUT/summary.tsv"
