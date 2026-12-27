#!/bin/bash
# On the rented machine, after first.sh: the new teachers and the drawings go where the trainings look for files, then the two full trainings, one on each GPU.
set -e; N=/kaggle/input/new
for t in ft19 ft20; do mkdir -p $N/teacher-$t; cp /root/out/teach/$t/ft_last.pt $N/teacher-$t/; done
mv /root/draw/draw0_*.bin /root/draw/drawheld_*.bin /root/draw/rows_draw*.json $N/ 2>/dev/null || ls $N/draw0_0.bin $N/rows_drawheld.json
cp /root/app/drop34.json /root/app/more34.json $N/
rm -rf /root/hf /root/tmpd /tmp/packs
export PYTHONUNBUFFERED=1
for k in a:0 b:1; do tmux new-session -d -s f34${k%:*} "CUDA_VISIBLE_DEVICES=${k#*:} python /root/app/f34${k%:*}.py > /root/out/f34${k%:*}.log 2>&1"; done
sleep 5; tmux ls; df -h / | tail -1
