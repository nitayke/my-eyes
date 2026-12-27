#!/bin/bash
# On this PC: brings the checkpoints of the trainings on the rented machine here every 10 minutes, so that a machine that disappears costs ten minutes and not the run. Ends when both runs are over.
#   bash ml/vast/pull.sh f34a f34b        -> ml/out/vast/f34a/{state.pt,last_ema.pt,ema_*.pt,run.log}
cd "$(dirname "$0")/../.."; read -r H P < ml/out/vast/where
S="ssh -i ml/out/vast/key_pc -p $P -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20"
get() { scp -q -i ml/out/vast/key_pc -P "$P" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR "root@$H:$1" "$2.part" 2>/dev/null && mv -f "$2.part" "$2"; }
while true; do
  over=0
  for n in "$@"; do
    mkdir -p "ml/out/vast/$n"; get "/root/out/$n.log" "ml/out/vast/$n/run.log"
    for f in $($S "root@$H" "cd /root/out/$n 2>/dev/null && stat -c '%n:%s:%Y' state.pt *ema*.pt 2>/dev/null"); do
      IFS=: read -r file size when <<< "$f"
      [ "$(cat "ml/out/vast/$n/$file.is" 2>/dev/null)" = "$size:$when" ] || { get "/root/out/$n/$file" "ml/out/vast/$n/$file" && echo "$size:$when" > "ml/out/vast/$n/$file.is" && echo "$(date +%H:%M) $n/$file $((size / 1000000)) MB"; }
    done
    grep -q "min\] exit" "ml/out/vast/$n/run.log" 2>/dev/null && over=$((over + 1))
  done
  [ $over = $# ] && { echo "all over"; break; }
  sleep 600
done
