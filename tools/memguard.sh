#!/bin/bash
# kill the retarget if available memory drops below 40 GB (shared server)
while pgrep -f retarget_g1_to_rpo.py >/dev/null; do
  a=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo)
  if [ "$a" -lt 40 ]; then pkill -9 -f retarget_g1_to_rpo.py; echo "memguard kill avail=${a}G $(date)"; fi
  sleep 5
done
