#!/bin/sh
# sheet.sh NAME f1 f2 ... : join stills out/NAME_XXXX.png into out/s.jpg
n=$1; shift; i=""; k=0; l=""
for f in "$@"; do i="$i -i out/${n}_$(printf %04d $f).png"; l="$l[$k]scale=460:-1[v$k];"; k=$((k+1)); done
half=$((k/2)); a=""; b=""; j=0
while [ $j -lt $k ]; do if [ $j -lt $half ]; then a="$a[v$j]"; else b="$b[v$j]"; fi; j=$((j+1)); done
ffmpeg -y -loglevel error $i -filter_complex "$l${a}hstack=$half[x];${b}hstack=$((k-half))[y];[x][y]vstack" -q:v 3 out/s.jpg
