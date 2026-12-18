#!/system/bin/sh
# Runs ON THE PHONE (adb shell user), started by tools/battery_ab.sh. Survives adb disconnects, so the PC and
# WiFi can go away. A/B battery test: the same scripted scrolling with our service on and off, ABBA order
# (on, off, off, on) to cancel drift, then the screen goes off and an overnight idle drain is sampled.
#   $1 service component (pkg/class)   $2 minutes per phase   $3 abort below this battery %   $4 idle hours after
#   $5 scenario: scroll (TikTok/YouTube/Facebook feeds) | watch (a YouTube video playing, then reading a long
#      Wikipedia article in Chrome with a slow swipe every 10 s)
# Output: /data/local/tmp/bat/ (samples.csv, run.log, gfx_*.txt, mem_*.txt, batterystats_*.txt)
# Restores everything it changes (accessibility list, auto-brightness, media volume) when it ends or aborts.

SVC="$1"; PHASE_MIN="${2:-15}"; MIN_LEVEL="${3:-40}"; IDLE_HOURS="${4:-8}"; SCEN="${5:-scroll}"
PKG="${SVC%%/*}"
OUT=/data/local/tmp/bat
rm -rf "$OUT"; mkdir -p "$OUT"; cd "$OUT" || exit 1
B=/sys/class/power_supply/battery

log() { echo "$(date +%s) $*" >> "$OUT/run.log"; }
level() { dumpsys battery | sed -n 's/^ *level: //p' | head -1; }
plugged() { dumpsys battery | grep -E '(AC|USB|Wireless) powered: true' >/dev/null; }

# ---- remember what we change -------------------------------------------------------------------------
ORIG_SVCS=$(settings get secure enabled_accessibility_services)
ORIG_BMODE=$(settings get system screen_brightness_mode)
ORIG_VOL=$(cmd media_session volume --stream 3 --get 2>/dev/null | sed -n 's/.*volume is \([0-9]*\).*/\1/p')
log "start scen=$SCEN svc=$SVC phase_min=$PHASE_MIN min_level=$MIN_LEVEL idle_h=$IDLE_HOURS orig_bmode=$ORIG_BMODE orig_vol=$ORIG_VOL"
log "orig_svcs=$ORIG_SVCS"

others() {   # the user's other accessibility services, without any build of ours (spike/play/collector)
    [ "$ORIG_SVCS" = "null" ] && return
    echo "$ORIG_SVCS" | tr ':' '\n' | grep -v -E '^app\.(filterspike|imagefilter|enay)' | grep -v '^$' | paste -sd: -
}

set_service() {   # on | off
    o=$(others)
    if [ "$1" = on ]; then list="${o:+$o:}$SVC"; else list="$o"; fi
    if [ -z "$list" ]; then settings put secure enabled_accessibility_services '""'
    else settings put secure enabled_accessibility_services "$list"; fi
    [ "$1" = on ] && settings put secure accessibility_enabled 1
    sleep 4
    en=$(dumpsys accessibility | grep -i 'enabled services' | head -1)
    case "$en" in *"$SVC"*) got=on ;; *) got=off ;; esac
    if [ "$got" != "$1" ] && [ "$1" = on ]; then   # HyperOS sometimes resets the list right after (CLAUDE.md)
        settings put secure enabled_accessibility_services "$list"; settings put secure accessibility_enabled 1; sleep 4
        en=$(dumpsys accessibility | grep -i 'enabled services' | head -1)
        case "$en" in *"$SVC"*) got=on ;; *) got=off ;; esac
    fi
    log "service want=$1 got=$got"
}

restore() {
    if [ "$ORIG_SVCS" = "null" ] || [ -z "$ORIG_SVCS" ]; then settings put secure enabled_accessibility_services '""'
    else settings put secure enabled_accessibility_services "$ORIG_SVCS"; settings put secure accessibility_enabled 1; fi
    [ -n "$ORIG_BMODE" ] && [ "$ORIG_BMODE" != "null" ] && settings put system screen_brightness_mode "$ORIG_BMODE"
    [ -n "$ORIG_VOL" ] && cmd media_session volume --stream 3 --set "$ORIG_VOL" >/dev/null 2>&1
    log "restored settings"
}
trap 'restore; echo idle > "$OUT/phase"; exit 1' INT TERM HUP

# ---- wait for the charger to be unplugged ----------------------------------------------------------------
n=0
while plugged; do
    [ $n -eq 0 ] && log "waiting for the charger to be unplugged"
    n=$((n + 1)); [ $n -gt 120 ] && { log "abort: still charging after 10 min"; exit 1; }
    sleep 5
done
sleep 60   # time to put the phone down
L0=$(level)
[ "$L0" -lt $((MIN_LEVEL + 15)) ] && { log "abort: battery $L0% too low to start"; exit 1; }

# ---- sampler (background): every 5 s while active, every 5 min when idle ------------------------------------
echo setup > "$OUT/phase"
echo "ts,phase,level,current_now,charge_counter,temp,voltage_now" > "$OUT/samples.csv"
(
    while :; do
        ph=$(cat "$OUT/phase")
        [ "$ph" = done ] && break
        # sysfs is permission-denied for the shell on HyperOS (Redmi 13, 17 Dec 2026): no current_now there.
        # dumpsys battery gives level, charge counter (units vary by vendor), temperature and voltage.
        db=$(dumpsys battery)
        f() { echo "$db" | sed -n "s/^ *$1: //p" | head -1; }
        echo "$(date +%s),$ph,$(f level),$(cat $B/current_now 2>/dev/null),$(f 'Charge counter'),$(f temperature),$(f voltage)" >> "$OUT/samples.csv"
        if [ "$ph" = idle ]; then sleep 300; else sleep 5; fi
    done
) &

# ---- fixed conditions --------------------------------------------------------------------------------
settings put system screen_brightness_mode 0          # keep today's brightness, no auto changes
cmd media_session volume --stream 3 --set 0 >/dev/null 2>&1   # silent at night
dumpsys batterystats | grep -m1 -i 'capacity:' > "$OUT/capacity.txt"
dumpsys batterystats --reset > /dev/null

SIZE=$(wm size | sed -n 's/.*Override size: //p'); [ -z "$SIZE" ] && SIZE=$(wm size | sed -n 's/.*Physical size: //p')
W=${SIZE%x*}; H=${SIZE#*x}
X=$((W / 2)); Y1=$((H * 72 / 100)); Y2=$((H * 32 / 100))
APPS=""
if [ "$SCEN" = watch ]; then CANDS="com.google.android.youtube com.android.chrome"
else CANDS="com.zhiliaoapp.musically com.google.android.youtube com.facebook.katana"; fi
# watch: a modest animated film (the screen keeps changing), restarted at 0 every phase, and a long article with photos.
VIDEO="https://youtu.be/aqz-KE-bpKQ?t=1"   # Big Buck Bunny (Blender Foundation), 10 min; youtu.be ?t= starts there, watch?v=&t=0 resumed
ARTICLE="https://he.wikipedia.org/wiki/%D7%99%D7%A8%D7%95%D7%A9%D7%9C%D7%99%D7%9D"
for p in $CANDS; do
    pm path "$p" >/dev/null 2>&1 && APPS="$APPS $p"
done
log "screen=${W}x${H} apps=$APPS level=$L0"
NAPPS=$(echo $APPS | wc -w)
[ "$NAPPS" -eq 0 ] && { log "abort: no feed app installed"; restore; echo done > "$OUT/phase"; exit 1; }
PER_APP=$((PHASE_MIN * 60 / NAPPS))

ABORT=0
# Our protected-screen question (SecureGate) is the only full-screen TOUCHABLE window of ours; it blocks the swipes.
# TikTok's splash is FLAG_SECURE and raised it on 17 Dec 2026 (answer now remembered for TikTok). If it shows up
# anyway: tick "don't ask again" and press "show anyway" (Redmi 13 positions), else go home and relaunch the app.
gate_shown() {
    [ "$(dumpsys window windows | grep -A3 "u0 $PKG}:" | grep -A1 '(fillxfill)' | grep 'fl=' | grep -vc NOT_TOUCHABLE)" -gt 0 ]
}
clear_gate() {   # pkg
    gate_shown || return 0
    log "protected-screen question shown in $1: answering"
    input tap $((W * 915 / 1080)) $((H * 1358 / 2460)); sleep 0.5
    input tap $((W * 587 / 1080)) $((H * 1523 / 2460)); sleep 2
    gate_shown || return 0
    log "question still shown: home + relaunch"
    input keyevent 3; sleep 2
    monkey -p "$1" -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1; sleep 4
}

open_app() {   # pkg
    case "$SCEN/$1" in
        watch/com.google.android.youtube) am start -a android.intent.action.VIEW -d "$VIDEO" -p "$1" >/dev/null 2>&1 ;;
        watch/com.android.chrome) am start -a android.intent.action.VIEW -d "$ARTICLE" -p "$1" >/dev/null 2>&1 ;;
        *) monkey -p "$1" -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1 ;;
    esac
}
in_front() { dumpsys window | grep -m1 mCurrentFocus | grep -q "$1"; }

scroll_app() {   # pkg seconds
    sy1=$Y1; sy2=$Y2; swipe=1
    case "$SCEN/$1" in
        watch/com.google.android.youtube) am start -a android.intent.action.VIEW -d "$VIDEO" -p "$1" >/dev/null 2>&1; swipe=0 ;;
        watch/com.android.chrome) am start -a android.intent.action.VIEW -d "$ARTICLE" -p "$1" >/dev/null 2>&1
            sy1=$((H * 60 / 100)); sy2=$((H * 45 / 100)) ;;
        *) monkey -p "$1" -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1 ;;
    esac
    sleep 6
    clear_gate "$1"
    end=$(( $(date +%s) + $2 - 6 ))
    case "$SCEN/$1" in
        watch/*) dur=800; gap=10 ;;
        */com.zhiliaoapp.musically) dur=200; gap=6 ;;
        *) dur=450; gap=3 ;;
    esac
    k=0
    while [ "$(date +%s)" -lt "$end" ]; do
        # 18 Dec 2026: YouTube left for the home screen seconds into the first watch run; bring the app back.
        if ! in_front "$1"; then log "$1 not in front: reopening"; open_app "$1"; sleep 6; fi
        # 18 Dec 2026: the 10 min video ended mid-run (YouTube resumes where it stopped), so phases 3-4 watched an
        # end screen. A finished video reopened starts again from 0.
        if [ "$SCEN/$1" = watch/com.google.android.youtube ] &&
            ! dumpsys media_session | grep -m1 'state=PlaybackState' | grep -q 'PLAYING'; then
            log "video not playing: reopening"; open_app "$1"; sleep 6
        fi
        [ $swipe -eq 1 ] && input swipe $X $sy1 $X $sy2 $dur
        sleep $gap
        k=$((k + 1)); [ $((k % 8)) -eq 0 ] && clear_gate "$1"   # same check in both arms
        if [ "$(level)" -lt "$MIN_LEVEL" ]; then log "abort: battery below $MIN_LEVEL%"; ABORT=1; return; fi
    done
}

i=0
for ph in on off off on; do
    i=$((i + 1))
    set_service $ph
    for p in $APPS; do dumpsys gfxinfo "$p" reset >/dev/null; done
    echo "$i-$ph" > "$OUT/phase"
    log "phase $i-$ph begin level=$(level)"
    for p in $APPS; do scroll_app "$p" $PER_APP; [ $ABORT -eq 1 ] && break; done
    for p in $APPS; do dumpsys gfxinfo "$p" > "$OUT/gfx_${i}-${ph}_$p.txt"; done
    [ "$ph" = on ] && dumpsys meminfo "$PKG" > "$OUT/mem_${i}.txt"
    log "phase $i-$ph end level=$(level)"
    [ $ABORT -eq 1 ] && break
done

dumpsys batterystats --charged "$PKG" > "$OUT/batterystats_active.txt" 2>&1
restore
input keyevent 3      # home
sleep 2
echo idle > "$OUT/phase"
input keyevent 223    # screen off
log "active part done, idle sampling for ${IDLE_HOURS}h"
end=$(( $(date +%s) + IDLE_HOURS * 3600 ))
while [ "$(date +%s)" -lt "$end" ]; do sleep 600; done
echo done > "$OUT/phase"
log "finished level=$(level)"
