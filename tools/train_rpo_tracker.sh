#!/bin/bash
# Launch an RPO SuperMimic tracker run and snapshot every new checkpoint.
# usage: train_rpo_tracker.sh NAME GPU MAX_ITERS PACK [extra train args...]
# TASK=SuperMimic-GenCoord-RPO-Robust MOD=rpolab.finetune_tracker for the robust / fine-tune runs (RPOR_* env vars)
W=${RPO_WS:-$HOME/supermimic_rpo}
PY=${SM_ROOT:-$HOME/supermimic}/supermimic/.venv/bin/python
TASK=${TASK:-SuperMimic-GenCoord-RPO}; MOD=${MOD:-rpolab.train_tracker}
NAME=$1; GPU=$2; IT=$3; PACK=$4; shift 4
mkdir -p $W/runs $W/snapshots/$NAME; cd $W/runs
LOG=$W/logs/$NAME.log; SNAP=$W/snapshots/$NAME
before=$(ls -d logs/$TASK/*/ 2>/dev/null | sort | tail -1)
PYTHONPATH=$W CUDA_VISIBLE_DEVICES=$GPU WANDB_MODE=offline nohup $PY -u -m $MOD \
  $TASK --num-envs ${NUM_ENVS:-4096} --motion-file $PACK \
  --runner.actor-obs proprio --runner.history-length 10 --runner.max-iterations $IT "$@" > $LOG 2>&1 &
PID=$!; echo $PID > $W/logs/$NAME.pid; echo "pid $PID"
for i in $(seq 240); do
  R=$(ls -d logs/$TASK/*/ 2>/dev/null | sort | tail -1)
  [ "$R" != "$before" ] && [ -n "$R" ] && break; sleep 5; R=""
done
echo "run dir $W/runs/$R" | tee $SNAP/RUN_DIR
last=""
while kill -0 $PID 2>/dev/null; do
  m=$(stat -c %Y $R/actor.pt 2>/dev/null)
  if [ -n "$m" ] && [ "$m" != "$last" ]; then
    sleep 20
    it=$(grep -c "Learning iteration" $LOG)
    d=$SNAP/$(date +%m%d_%H%M)_log${it}; mkdir -p $d; cp $R/actor.pt $R/world_model.pt $d/; cp $R/critic.pt $d/ 2>/dev/null; last=$m
  fi
  sleep 30
done
echo "exited $(date)" >> $SNAP/RUN_DIR
