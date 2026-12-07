#!/bin/bash
# Retrain on the fixed MJCF (shin capsule no longer overlaps the foot), warm-started from the old-model runs.
#   tracker: rpo_v3 snapshot -> rpo_v3fix (TRACKER_GPU, 40k it)
#   get-up : v2dc model_6000 -> v2dcfix (RPO-Getup-DC, 3000 it) -> v3gentle (RPO-Getup-DC-Gentle, 5000 it)   (GETUP_GPU)
#   settle : settle_supine_A -> settle_supine_B (1500 it), settle_prone_A model_2000 -> settle_prone_B (3000 it)  (SETTLE_GPU)
# usage: train_fix_chain.sh TRACKER_GPU GETUP_GPU SETTLE_GPU TRACKER_SNAPSHOT
W=${RPO_WS:-$HOME/supermimic_rpo}; PY=${SM_ROOT:-$HOME/supermimic}/supermimic/.venv/bin/python
TG=$1; GG=$2; SG=$3; SNAP=$4
D=$W/runs/logs/rsl_rl/rpo_getup
cd $W
res() {  # RUN_NAME -> resume args from its newest checkpoint
  local R=$(ls -d $D/*_$1 | sort | tail -1); local C=$(ls $R/model_*.pt | sort -V | tail -1)
  echo --agent.resume True --agent.load-run $(basename $R) --agent.load-checkpoint $(basename $C)
}
TASK=SuperMimic-GenCoord-RPO-Robust MOD=rpolab.finetune_tracker NUM_ENVS=2048 RPOR_TERRAIN=1 RPOR_DELAY=4 RPOR_STILL=-0.05 \
  nohup tools/watchdog_tracker.sh rpo_v3fix $TG 40000 $W/data/rpo_pack_v3 --init $SNAP --init-critic $SNAP/critic.pt \
  > logs/wd_rpo_v3fix.log 2>&1 < /dev/null &
nohup bash -c "tools/train_settle.sh supine $SG B $(res settle_supine_A) --agent.max-iterations 1500; \
  tools/train_settle.sh prone $SG B $(res settle_prone_A) --agent.max-iterations 3000" > logs/settle_chain_fix.log 2>&1 < /dev/null &
G() {  # TASK RUN ITERS RESUME_RUN
  echo "[g] $(date +%F_%T) $1 $2 $3 from $4"
  local a=$(res $4)
  cd $W/runs; PYTHONPATH=$W CUDA_VISIBLE_DEVICES=$GG WANDB_MODE=offline $PY -u -m rpolab.train_getup $1 \
    --env.scene.num-envs 4096 --agent.logger tensorboard --agent.run-name $2 --agent.max-iterations $3 $a > $W/logs/getup_$2.log 2>&1
  echo "[g] $(date +%F_%T) $2 exit $? $(grep -a 'Learning iteration' $W/logs/getup_$2.log | tail -1)"; cd $W
}
export -f G res; export W PY D GG
nohup bash -c "G RPO-Getup-DC v2dcfix 3000 v2dc; G RPO-Getup-DC-Gentle v3gentle 5000 v2dcfix" > logs/getup_chain_fix.log 2>&1 < /dev/null &
echo launched
