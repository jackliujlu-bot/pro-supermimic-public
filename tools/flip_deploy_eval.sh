#!/bin/bash
# Deploy-style RPO backflip acceptance on 4 floors: 11 distinct transition clips x TRIALS, held-out seeds.
# usage: flip_deploy_eval.sh FLIP.onnx OUT_DIR DANCE.onnx [TRIALS=3]
W=${RPO_WS:-$HOME/supermimic_rpo}; F=$(readlink -f $1); mkdir -p $2; O=$(readlink -f $2)
V=$(readlink -f $3); N=${4:-3}
PY=${SM_ROOT:-$HOME/supermimic}/supermimic/.venv/bin/python
cd $W/deploy_rpo; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=$W
C=$(ls $W/data/rpo_flipx/clips/flipx/flip_360_*_x.npz | grep -v "_M_x.npz")
for f in hard:"" soft:"--soft 1.0" rough:"--terrain 0.015" roughsoft:"--terrain 0.015 --soft 0.6"; do
  n=${f%%:*}; a=${f#*:}
  for c in $C; do nice $PY flip_deploy_eval.py $V $F $c --trials $N --seed-base 5000 $a > $O/${n}_$(basename $c .npz).txt 2>&1 & done
  wait  # one floor at a time: 11 CPU processes (shared server)
done
for n in hard soft rough roughsoft; do
  echo "$n $(cat $O/${n}_*.txt | grep -c ': FLIP') / $(cat $O/${n}_*.txt | grep -cE 'seed [0-9]+:')  (fell after rotating: $(cat $O/${n}_*.txt | grep -c ': fell'), no rotation: $(cat $O/${n}_*.txt | grep -c ': no-rot'))"
done | tee $O/summary.txt
