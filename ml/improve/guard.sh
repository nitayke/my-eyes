#!/bin/bash
# On the rented machine from its first minute (ml/improve/train.py puts it into the start command): ends the machine by its own key, whether the PC that rented it is open or not.
#   guard.sh CAP_SECONDS START_SECONDS        dies: at the cap; when no training was started in time; 10 minutes after the end when the keeper has everything (KEPT), or 3 hours after the end in any case
O=/root/out; mkdir -p $O; [ -s /root/born ] || date +%s > /root/born; B=$(cat /root/born)
U=https://console.vast.ai/api/v0/instances/$CONTAINER_ID/; H="Authorization: Bearer $CONTAINER_API_KEY"
which curl >/dev/null || { apt-get update -qq; apt-get install -y -qq curl; } >/dev/null 2>&1
curl -s -o /dev/null -w '%{http_code}' -H "$H" "$U" > /root/self.txt
while true; do
  N=$(date +%s); A=$((N - B)); why=
  [ $A -gt "$1" ] && why="time cap"
  [ ! -e $O/STARTED ] && [ $A -gt "$2" ] && why="nothing was started"
  if [ -e $O/END ]; then E=$((N - $(stat -c %Y $O/END))); { [ -e $O/KEPT ] && [ $E -gt 600 ]; } || [ $E -gt 10800 ] && why="over"; fi
  [ -n "$why" ] && { echo "$(date) $why" >> $O/guard.log; curl -s -X DELETE -H "$H" "$U" >> $O/guard.log 2>&1; }
  sleep 30
done
