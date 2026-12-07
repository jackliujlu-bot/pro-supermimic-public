#!/bin/bash
# After the full BONES retarget: pack -> v3 pack (+ human get-ups) -> floor pool -> launch tracker + settle.
# usage: pipeline_main.sh TRACKER_GPU SETTLE_GPU
set -e
W=${RPO_WS:-$HOME/supermimic_rpo}; G=${SM_ROOT:-$HOME/supermimic}
PY=$G/supermimic/.venv/bin/python
TG=$1; SG=$2
cd $W
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[p] $(date +%T) pack main"
nice $PY -I tools/pack_rpo.py --r1 data/rpo_bones50 --out data/rpo_pack_main --workers 24 2>&1 | tail -3
echo "[p] $(date +%T) pack v3"
L=data/rpo_lafan_getups/clips
nice $PY -I tools/pack_finetune.py --base data/rpo_pack_main --out data/rpo_pack_v3 \
  --clip $L/lafan_prone.npz:600 --clip $L/lafan_prone_x1.25.npz:600 --clip $L/lafan_supine.npz:600 \
  --clip $L/lafan_supine_x1.25.npz:600 --clip data/rpo_extra/clips/getup_supine.npz:400 2>&1 | tail -1
echo "[p] $(date +%T) floor pool"
# start states only need valid RPO poses, not a close human match: floor clips are packed with a loose foot
# filter (deep crouch / sit-on-heels / kneel exceed RPO's knee-ankle range: feet miss the human's by 5-16 cm)
M=${SEED_ROOT:-$HOME/bones_seed}/metadata/seed_metadata_v004.csv
$PY -I tools/floor_list.py $M data/rpo_bones50/stats.csv data/floor_list.csv
RPO_PACK_FOOT_MEAN=0.2 RPO_PACK_FOOT_P99=0.4 nice $PY -I tools/pack_rpo.py --r1 data/rpo_bones50 \
  --out data/rpo_pack_floor --list data/floor_list.csv --workers 24 2>&1 | tail -2
# G1 used pelvis z < 0.55 m; RPO is 0.841x as tall
nice $PY -I $G/tools/build_floor_pool.py --pack data/rpo_pack_floor \
  --meta $M \
  --out data/rpo_floor_pool.npz --max-z 0.46 2>&1 | tail -3
echo "[p] $(date +%T) launch tracker on gpu$TG"
TASK=SuperMimic-GenCoord-RPO-Robust MOD=rpolab.finetune_tracker NUM_ENVS=2048 \
  RPOR_TERRAIN=1 RPOR_DELAY=4 RPOR_STILL=-0.05 \
  nohup tools/watchdog_tracker.sh rpo_v3 $TG 100000 $W/data/rpo_pack_v3 > logs/wd_rpo_v3.log 2>&1 &
echo "[p] $(date +%T) launch settle chain on gpu$SG"
nohup bash -c "tools/train_settle.sh supine $SG A --agent.max-iterations 4500; tools/train_settle.sh prone $SG A --agent.max-iterations 4500" > logs/settle_chain.log 2>&1 &
echo "[p] $(date +%T) launch get-up chain on gpu$SG"
nohup tools/train_getup_chain.sh $SG > logs/getup_chain.log 2>&1 &
echo "[p] launched"
