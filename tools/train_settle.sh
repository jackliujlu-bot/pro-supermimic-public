#!/bin/bash
# usage: train_settle.sh supine|prone GPU STAGE(A|B) [extra args]
W=${RPO_WS:-$HOME/supermimic_rpo}; PY=${SM_ROOT:-$HOME/supermimic}/supermimic/.venv/bin/python
n=$1; gpu=$2; st=$3; shift 3
cd $W/runs
RPOSETTLE_CLIP=$W/data/rpo_lafan_getups/clips/lafan_$n.npz PYTHONPATH=$W CUDA_VISIBLE_DEVICES=$gpu WANDB_MODE=offline   $PY -u -m rpolab.train_getup RPO-Settle --env.scene.num-envs ${NUM_ENVS:-4096} --agent.run-name settle_${n}_$st --agent.logger tensorboard "$@" > $W/logs/settle_${n}_$st.log 2>&1
