#!/usr/bin/env bash
# Locked test v4 collection (21 Dec 2026): opens public feeds/search pages by deep link (no typing in any app)
# and pulls scan dumps (clean frame + regions + f18 decisions) with sample_feed.sh.
# Usage: tools/collect_v4.sh <out root> <samples per query> [queries file]
# Queries file lines: <name>|<url or intent data>[|<package>]
# Output stays under tools/build (gitignored): screens of the user's phone never leave the PC.
set -u
export MSYS_NO_PATHCONV=1
OUT=${1:?out root}; N=${2:?samples}; Q=${3:-$(dirname "$0")/collect_v4_queries.txt}
A="${LOCALAPPDATA:-}/Android/Sdk/platform-tools/adb.exe"; [ -x "$A" ] || A=adb
SERIAL=${SERIAL:-192.168.68.133:5555}
here=$(dirname "$0")
while IFS="|" read -r -u 3 name url pkg; do
  [ -z "$name" ] || [ "${name:0:1}" = "#" ] && continue
  [ -d "$OUT/$name" ] && [ "$(ls "$OUT/$name" | wc -l)" -ge "$N" ] && { echo "skip $name"; continue; }
  "$A" connect "$SERIAL" >/dev/null 2>&1   # Wi-Fi adb drops to offline now and then: reconnect per query
  "$A" -s "$SERIAL" shell input keyevent KEYCODE_WAKEUP
  if [ -n "${pkg:-}" ]; then
    "$A" -s "$SERIAL" shell am start -a android.intent.action.VIEW -d "'$url'" -p "$pkg" >/dev/null 2>&1
  else
    "$A" -s "$SERIAL" shell am start -a android.intent.action.VIEW -d "'$url'" >/dev/null 2>&1
  fi
  sleep 8
  fg=$("$A" -s "$SERIAL" shell dumpsys window | grep -m1 mCurrentFocus | tr -d '\r')
  echo "== $name: $fg"
  if [ "${name:0:3}" = "fb_" ]; then
    # Facebook: only public pages. A dead link lands in the personal feed (another activity): never sample that.
    case "$fg" in *ImmersivePortraitActivity*) ;; *) echo "skip $name: not a page"; "$A" -s "$SERIAL" shell input keyevent KEYCODE_HOME; continue;; esac
    for _ in 1 2 3; do "$A" -s "$SERIAL" shell input swipe 540 1900 540 700 400; sleep 1; done   # past "followed by <friends>"
  fi
  bash "$here/sample_feed.sh" "$OUT/$name" "$N" "$SERIAL"
done 3< "$Q"
# portrait lock back (some apps flip accelerometer_rotation)
"$A" -s "$SERIAL" shell settings put system accelerometer_rotation 0
"$A" -s "$SERIAL" shell settings put system user_rotation 0
echo done
