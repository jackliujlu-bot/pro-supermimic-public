#!/bin/bash
# wait for the fixed-model tracker to finish, then fine-tune the backflip from its final snapshot (G1 flip3 recipe)
W=${RPO_WS:-$HOME/supermimic_rpo}; cd $W
until grep -aqE "exited normally|finished|too many" logs/wd_rpo_v3fix.log; do sleep 60; done
S=$(ls -d snapshots/rpo_v3fix/*_log* | sort | tail -1); S=$W/$S
echo "[q] $(date +%F_%T) flip from $S"
TASK=SuperMimic-GenCoord-RPO-Robust MOD=rpolab.finetune_tracker NUM_ENVS=2048 RPOR_DELAY=4 RPOR_STILL=-0.05 \
  tools/watchdog_tracker.sh rpo_flipfix 3 30000 $W/data/rpo_pack_flipxft --init $S --init-critic $S/critic.pt > logs/wd_rpo_flipfix.log 2>&1
echo "[q] $(date +%F_%T) flip done"
