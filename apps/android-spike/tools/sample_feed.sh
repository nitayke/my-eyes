#!/usr/bin/env bash
# Scrolls the app on screen and pulls a scan dump (clean frame + decisions) per step.
# Usage: tools/sample_feed.sh <out dir> <count> [adb serial]
# Review with: python tools/annotate_dump.py <out dir>/* --sheet sheet.png
# Dumps contain screenshots of the user's screen: keep them under tools/build (gitignored).
set -u
export MSYS_NO_PATHCONV=1   # Git Bash would rewrite /storage/... into a Windows path
OUT=${1:?out dir}; N=${2:?count}; SERIAL=${3:-}
A="${LOCALAPPDATA:-}/Android/Sdk/platform-tools/adb.exe"; [ -x "$A" ] || A=adb
S=(); [ -n "$SERIAL" ] && S=(-s "$SERIAL")
FILES=/storage/emulated/0/Android/data/app.filterspike/files
mkdir -p "$OUT"
for i in $(seq -w 1 "$N"); do
  # Wi-Fi adb drops to "offline" now and then: reconnect before each sample
  [ -n "$SERIAL" ] && [ "$("$A" -s "$SERIAL" get-state 2>/dev/null)" != device ] && { "$A" disconnect "$SERIAL" >/dev/null 2>&1; "$A" connect "$SERIAL" >/dev/null 2>&1; sleep 2; }
  "$A" "${S[@]}" shell input swipe 540 1900 540 900 450      # ~half a screen
  sleep 3
  "$A" "${S[@]}" shell touch "$FILES/dump_next"
  "$A" "${S[@]}" shell input swipe 540 1500 540 1470 200     # tiny move: triggers one scan
  sleep 3.5
  rm -rf "$OUT/$i"
  "$A" "${S[@]}" pull "$FILES/dump" "$OUT/$i" >/dev/null 2>&1 && echo "sample $i" || echo "sample $i: no dump"
done
