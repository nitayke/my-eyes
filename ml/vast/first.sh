#!/bin/bash
# On the rented machine, when the data is complete (/kaggle/SENT): the two teachers, one on each GPU, and beside them the pack of drawings on the first one.
cd /root/app; until [ -s /kaggle/SENT ]; do sleep 5; done
read -r n b < /kaggle/SENT; echo "sent $n files, $b bytes; here $(find /kaggle/input -type f -not -path '*/new/*' | wc -l) files, $(find /kaggle/input -type f -not -path '*/new/*' -printf '%s\n' | awk '{s+=$1} END {printf "%.0f", s}') bytes"
for f in $(find /kaggle/input -name probe_heads.pt); do cp probe_heads_new.pt "$f"; echo "new linear layers in $f"; done
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false GUIDE=v9
WORKERS=24 python teach.py > /root/out/teach.log 2>&1 &
until grep -q "speedtest over" /root/hf.log; do sleep 5; done
mkdir -p /root/draw /root/tmpd; CUDA_VISIBLE_DEVICES=0 WORKERS=12 HP_ROOT=/kaggle/input HP_OUT=/root/draw HP_TMP=/root/tmpd python draw.py > /root/out/draw.log 2>&1 &
wait; echo "first part over"
