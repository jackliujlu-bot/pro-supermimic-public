#!/bin/bash
# usage: gpu_wait_run.sh GPU NEED_MIB WAIT_PID -- command...
# Wait until WAIT_PID (0 = none) exits and GPU has >= NEED_MIB free for 3 checks in a row, then exec command.
GPU=$1; NEED=$2; WP=$3; shift 4
while [ "$WP" != 0 ] && kill -0 $WP 2>/dev/null; do sleep 60; done
ok=0
while [ $ok -lt 3 ]; do
  f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits | tr -d " ")
  if [ "$f" -ge "$NEED" ]; then ok=$((ok+1)); else ok=0; fi
  echo "[q] $(date +%T) gpu$GPU free ${f}MiB need $NEED ok=$ok"; sleep 60
done
echo "[q] $(date +%F_%T) launch: $*"
exec "$@"
