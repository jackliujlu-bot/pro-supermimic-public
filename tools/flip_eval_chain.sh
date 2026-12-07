#!/bin/bash
# export final flip + interim dance tracker, then run the 4-floor backflip acceptance
cd ${RPO_WS:-$HOME/supermimic_rpo}
PY=${SM_ROOT:-$HOME/supermimic}/supermimic/.venv/bin/python
C=data/rpo_flipx/clips/flipx/flip_360_001__A304_x.npz
FR=runs/logs/SuperMimic-GenCoord-RPO-Robust/2026-12-02_21-26-04
DS=$1
export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0
[ -f exports/flip_final/tracker.onnx ] || $PY tools/export_tracker_rpo.py $FR $C exports/flip_final/tracker.onnx 2>&1 | tail -1
mkdir -p exports/dance_interim; $PY tools/export_tracker_rpo.py $DS $C exports/dance_interim/tracker.onnx 2>&1 | tail -1; echo $DS > exports/dance_interim/SOURCE
tools/flip_deploy_eval.sh exports/flip_final/tracker.onnx exports/flipeval/flip_final exports/dance_interim/tracker.onnx 3
