#!/bin/bash
# wait for get-up v3gentle and the backflip, export both, then run the full acceptance
W=${RPO_WS:-$HOME/supermimic_rpo}; cd $W
PY=${SM_ROOT:-$HOME/supermimic}/supermimic/.venv/bin/python
until grep -aq "v3gentle exit" logs/getup_chain_fix.log && grep -aq "flip done" logs/q_flipfix.log; do sleep 60; done
echo "[q] $(date +%F_%T) export"
export PYTHONPATH=$W CUDA_VISIBLE_DEVICES=0
d=$(ls -d runs/logs/rsl_rl/rpo_getup/*_v3gentle | tail -1); C=$(ls $d/model_*.pt | sort -V | tail -1); echo "getup $C"
$PY -I tools/export_getup_rpo.py $C exports/getup_v3 2>&1 | tail -1
FR=$(sed -n "s/^run dir //p" snapshots/rpo_flipfix/RUN_DIR); echo "flip $FR"
$PY tools/export_tracker_rpo.py $FR data/rpo_flipx/clips/flipx/flip_360_001__A304_x.npz exports/flip_final_fix/tracker.onnx 2>&1 | tail -1
echo "[q] $(date +%F_%T) accept"
tools/accept_rpo.sh reports/accept/final exports/tracker_final/tracker.onnx exports/settle_supine/getup.onnx \
  exports/settle_prone/getup.onnx exports/getup_v3/getup.onnx exports/flip_final_fix/tracker.onnx
echo "[q] $(date +%F_%T) accept done"
