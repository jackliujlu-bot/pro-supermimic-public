#!/bin/bash
# Run train_rpo_tracker.sh with a hang watchdog: if the training log is silent for STALE s, kill the
# trainer and resume from the newest snapshot (--init/--init-critic) for the remaining iterations.
# usage: watchdog_tracker.sh NAME GPU MAX_ITERS PACK [extra args]   (TASK/MOD/NUM_ENVS/RPOR_* env as usual)
W=${RPO_WS:-$HOME/supermimic_rpo}; STALE=${STALE:-600}
NAME=$1; GPU=$2; TOTAL=$3; PACK=$4; shift 4
done_it=0; part=0; init=()
while true; do
  N=$NAME; [ $part -gt 0 ] && N=${NAME}_r$part
  left=$((TOTAL - done_it))
  if [ $left -le 100 ]; then echo "[wd] finished ($done_it/$TOTAL)"; exit 0; fi
  echo "[wd] $(date +%F_%T) start $N iters $left init ${init[*]}"
  rm -f $W/logs/$N.pid
  $W/tools/train_rpo_tracker.sh $N $GPU $left $PACK "${init[@]}" "$@" > $W/logs/$N.launcher.log 2>&1 &
  L=$!
  for i in $(seq 30); do [ -f $W/logs/$N.pid ] && break; sleep 2; done
  P=$(cat $W/logs/$N.pid)
  hung=0
  while kill -0 $P 2>/dev/null; do
    age=$(( $(date +%s) - $(stat -c %Y $W/logs/$N.log) ))
    # loading the motion pack can be silent for a long time: only watch once training has started
    if grep -aq "Learning iteration" $W/logs/$N.log && [ $age -gt $STALE ]; then
      echo "[wd] $(date +%F_%T) $N log silent ${age}s -> kill"
      kill $P; sleep 10; kill -9 $P 2>/dev/null; hung=1; break
    fi
    sleep 30
  done
  wait $L
  n=$(grep -ac "Learning iteration" $W/logs/$N.log); done_it=$((done_it + n * 10))
  crashed=0; grep -aq "Traceback" $W/logs/$N.log && crashed=1
  if [ $hung = 0 ] && [ $crashed = 0 ]; then echo "[wd] $(date +%F_%T) $N exited normally ($done_it/$TOTAL)"; exit 0; fi
  [ $crashed = 1 ] && echo "[wd] $(date +%F_%T) $N crashed: $(grep -a "Error" $W/logs/$N.log | tail -1)"
  snap=$(ls -d $W/snapshots/$N/*_log* 2>/dev/null | sort | tail -1)
  if [ -n "$snap" ] && [ -f $snap/actor.pt ]; then
    init=(--init $snap); [ -f $snap/critic.pt ] && init+=(--init-critic $snap/critic.pt)
  fi
  part=$((part + 1))
  if [ $part -gt 8 ]; then echo "[wd] too many restarts"; exit 1; fi
  sleep 30
done
