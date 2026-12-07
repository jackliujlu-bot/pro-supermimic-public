#!/bin/bash
# Standalone get-up fallback, trained as the G1 v3: RPO-Getup (v1, 4000 it) -> RPO-Getup-DC (v2, DC motor
# model, resume, 6000 it) -> RPO-Getup-DC-Gentle (v3, speed / torque margins, resume, 5000 it).
# usage: train_getup_chain.sh GPU
W=${RPO_WS:-$HOME/supermimic_rpo}; PY=${SM_ROOT:-$HOME/supermimic}/supermimic/.venv/bin/python
GPU=$1; cd $W/runs
D=$W/runs/logs/rsl_rl/rpo_getup
run() {  # TASK RUN_NAME ITERS [resume-from-run-name]
  local extra=()
  if [ -n "$4" ]; then
    local R=$(ls -d $D/*_$4 | sort | tail -1); local C=$(ls $R/model_*.pt | sort -V | tail -1)
    echo "[g] resume $C"; extra=(--agent.resume True --agent.load-run $(basename $R) --agent.load-checkpoint $(basename $C))
  fi
  echo "[g] $(date +%F_%T) $1 $2 $3"
  PYTHONPATH=$W CUDA_VISIBLE_DEVICES=$GPU WANDB_MODE=offline $PY -u -m rpolab.train_getup $1 \
    --env.scene.num-envs ${NUM_ENVS:-4096} --agent.logger tensorboard --agent.run-name $2 \
    --agent.max-iterations $3 "${extra[@]}" > $W/logs/getup_$2.log 2>&1
  echo "[g] $(date +%F_%T) $2 exit $? $(grep -a 'Learning iteration' $W/logs/getup_$2.log | tail -1)"
}
run RPO-Getup v1 4000
run RPO-Getup-DC v2dc 6000 v1
run RPO-Getup-DC-Gentle v3gentle 5000 v2dc
