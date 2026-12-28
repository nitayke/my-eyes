#!/usr/bin/env bash
# From the finished collecting jobs (ml/kaggle_women) to a labeling folder for Antigravity: ml/out/f36/label/r1/ANTIGRAVITY.md. Can be started again after a break: finished steps are skipped.
#   bash ml/women_label.sh          (needs ml/out/f36/women/p*/ and drop36.json, see ml/women_pick.py)
set -eu
export PYTHONUTF8=1
P=ml/.venv/Scripts/python; K=ml/.venv/Scripts/kaggle; O=ml/out/f36/label; S=nitayke/modesty-women-pick
[ -s $O/pool.json ] || $P ml/women_pick.py pool 2400
if [ ! -s $O/pool.tar ]; then
  timeout 60 $K kernels status $S 2>&1 | grep -q "RUNNING\|QUEUED\|COMPLETE" || $P ml/kaggle_push.py 14400 ml/kaggle_women/pick
  for i in $(seq 260); do
    s=$(timeout 60 $K kernels status $S 2>&1 | tail -1 || true)
    case "$s" in *COMPLETE*) break;; *ERROR*|*CANCEL*) echo "$s"; exit 1;; esac
    sleep 60
  done
  timeout 1800 $K kernels output $S -p $O -o > /dev/null
fi
[ -d $O/img ] || $P -c "import tarfile; tarfile.open('$O/pool.tar').extractall('$O/img', filter='data')"
echo "$(date +%H:%M) $(ls $O/img | wc -l) candidates with the teachers' answers are here"
$P ml/women_pick.py choose 800
[ -s $O/r1/map.json ] || $P ml/label_round.py make $O/r1 $O/list.json --keep-order --size 46
$P ml/women_pick.py handoff
date
