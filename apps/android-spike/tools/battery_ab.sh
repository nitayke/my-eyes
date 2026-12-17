#!/usr/bin/env bash
# Overnight battery A/B test (our service on vs off) on the user's phone. Needs wireless adb (a USB cable charges
# the phone and spoils the measurement). The test itself runs on the phone (tools/battery_phone.sh), so the PC can
# sleep and WiFi can drop. Touch the phone only when the user asks (root CLAUDE.md).
#
#   tools/battery_ab.sh start [phase_min=15] [min_level=40] [idle_hours=8] [scroll|watch]   push + start (then unplug)
#   tools/battery_ab.sh status                                              last log lines + sample count
#   tools/battery_ab.sh pull                                                copy results to tools/build/battery_<date>/ + report
#   tools/battery_ab.sh stop                                                kill it (settings are restored by its trap)
#
# SVC overrides the measured service (default: the Play build, which is what users get).
set -euo pipefail
export MSYS_NO_PATHCONV=1   # Git Bash would rewrite /data/local/tmp into a Windows path
ADB="${ADB:-C:/Users/user/AppData/Local/Android/Sdk/platform-tools/adb.exe}"
SVC="${SVC:-app.enay/app.filterspike.FilterService}"
HERE="$(cd "$(dirname "$0")" && pwd)"
command -v cygpath >/dev/null && HERE="$(cygpath -m "$HERE")"   # adb.exe needs C:/... paths
REMOTE=/data/local/tmp/battery_phone.sh

case "${1:-}" in
start)
    "$ADB" get-state >/dev/null
    "$ADB" shell pm path "${SVC%%/*}" >/dev/null || { echo "${SVC%%/*} is not installed"; exit 1; }
    "$ADB" push "$HERE/battery_phone.sh" "$REMOTE" >/dev/null
    "$ADB" shell "sed -i 's/\r$//' $REMOTE; chmod 755 $REMOTE"
    "$ADB" shell "setsid nohup sh $REMOTE '$SVC' ${2:-15} ${3:-40} ${4:-8} ${5:-scroll} >/dev/null 2>&1 < /dev/null &"
    sleep 3
    "$ADB" shell cat /data/local/tmp/bat/run.log
    echo "Started. Unplug the charger now; scrolling begins 60 s after unplugging."
    ;;
status)
    "$ADB" shell "tail -5 /data/local/tmp/bat/run.log; echo samples: \$(wc -l < /data/local/tmp/bat/samples.csv); cat /data/local/tmp/bat/phase"
    ;;
stop)
    # [b]: do not match this shell itself. -9: a TERM waits for the script's sleep (up to 10 min) and its trap would
    # later overwrite the phase file of a new run. Settings are restored at the end of the active part, not here.
    # toybox pkill -f also killed this adb shell itself (17 Dec 2026): kill by the PIDs ps shows instead.
    "$ADB" shell 'for p in $(ps -A -o PID,ARGS | grep "[b]attery_phone" | awk "{print \$1}"); do kill -9 $p; done; echo done > /data/local/tmp/bat/phase'
    echo "stopped; if it was mid-run, restore auto-brightness by hand (settings put system screen_brightness_mode 1)"
    ;;
pull)
    dest="$HERE/build/battery_$(date +%Y%m%d_%H%M)"
    mkdir -p "$dest"
    "$ADB" shell dumpsys batterystats --charged "${SVC%%/*}" > "$dest/batterystats_final.txt" || true
    "$ADB" pull /data/local/tmp/bat/. "$dest" >/dev/null
    echo "$dest"
    PY="$HERE/../../../ml/.venv/Scripts/python.exe"; [ -x "$PY" ] || PY=python
    "$PY" "$HERE/battery_report.py" "$dest"
    ;;
*)
    sed -n '2,12p' "$0"; exit 1 ;;
esac
