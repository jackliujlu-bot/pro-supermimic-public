#!/bin/bash
# Full RPO sim2sim acceptance (deploy stack, CPU MuJoCo, held-out seeds), modelled on the G1 final evaluation.
#   A unified stack (tracker + settle supine/prone): get-up from 5 fallen poses x 8, hard / soft mat / uneven floor
#   B v3 get-up fallback alone: 6 boot scenarios x 10, hard / soft / uneven
#   C dance + mid-dance push (3 dances x 4 trials x {no push, push}), hard / soft / uneven
#   D head mass 1 / 3 / 5 kg: unified get-up (5 poses x 4) + dance+push (3 dances x 2)
#   E backflip: 11 transition clips x 3 on 4 floors (flip_deploy_eval.sh)
# usage: accept_rpo.sh OUT TRACKER.onnx SETTLE_SUP.onnx SETTLE_PRO.onnx GETUP.onnx FLIP.onnx
W=${RPO_WS:-$HOME/supermimic_rpo}
O=$(readlink -f $1); TR=$(readlink -f $2); SS=$(readlink -f $3); SP=$(readlink -f $4); GU=$(readlink -f $5); FL=$(readlink -f $6)
mkdir -p $O; cd $W/deploy_rpo
PY=${SM_ROOT:-$HOME/supermimic}/supermimic/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=$W S2S_SEED_BASE=7000
U="$TR $SS motions/lafan_supine.npz $SP motions/lafan_prone.npz"
D="victory_dance_macarena_change_direction_R_001__A321 dance_hiphop_hip_hop_iv_R_001__A320 dance_latino_jive_sequence_R_002__A312"
FL_=(hard:"" soft:"--soft 1.0" rough:"--terrain 0.015")
run() { nice $PY sim2sim.py "$@" > /dev/null 2>&1; }
echo "[a] $(date +%T) A+B+C"
for f in "${FL_[@]}"; do n=${f%%:*}; a=${f#*:}
  for s in supine prone side sitting random; do
    run --getup $GU --unified $U --human-tilt 180 --scenarios $s --trials 8 --limit 25 $a --out $O/A_${n}_$s.json &
  done
  run --getup $GU --scenarios supine,prone,side,sitting,random,standing --trials 10 $a --out $O/B_$n.json &
  for d in $D; do
    run --getup $GU --unified $U --human-tilt 180 --scenarios standing --trials 4 --dance motions/$d.npz $a --out $O/C_${n}_$d.json &
  done
done
wait
echo "[a] $(date +%T) D"
for kg in 1 3 5; do
  for s in supine prone side sitting random; do
    S2S_HEAD_KG=$kg run --getup $GU --unified $U --human-tilt 180 --scenarios $s --trials 4 --limit 25 --out $O/D_${kg}kg_$s.json &
  done
  for d in $D; do
    S2S_HEAD_KG=$kg run --getup $GU --unified $U --human-tilt 180 --scenarios standing --trials 2 --dance motions/$d.npz --out $O/D_${kg}kg_dance_$d.json &
  done
done
wait
echo "[a] $(date +%T) E"
$W/tools/flip_deploy_eval.sh $FL $O/E_flip $TR 3 > /dev/null
echo "[a] $(date +%T) summary"
$PY - $O <<'PY' | tee $O/SUMMARY.txt
import glob, json, sys
O = sys.argv[1]
def res(pat, pred=lambda x: True):
  return [x for f in sorted(glob.glob(f"{O}/{pat}")) for x in json.load(open(f))["results"] if pred(x)]
def line(tag, r):
  if not r: return f"{tag}: (none)"
  ok = sum(x["ok"] for x in r)
  ts = [x["t_stand"] for x in r if x.get("t_stand")]
  return f"{tag}: {ok}/{len(r)}" + (f"  t_stand mean {sum(ts)/len(ts):.2f}s max {max(ts):.2f}s" if ts else "")
for n in ("hard", "soft", "rough"):
  print(line(f"A unified get-up  {n:5s}", res(f"A_{n}_*.json")),
        {f.split('_')[-1][:-5]: f"{sum(x['ok'] for x in json.load(open(f))['results'])}/{len(json.load(open(f))['results'])}" for f in sorted(glob.glob(f"{O}/A_{n}_*.json"))})
for n in ("hard", "soft", "rough"):
  r = res(f"B_{n}.json")
  print(line(f"B v3 get-up alone {n:5s}", r), {s: f"{sum(x['ok'] for x in r if x['scenario']==s)}/{sum(1 for x in r if x['scenario']==s)}" for s in sorted({x['scenario'] for x in r})})
for n in ("hard", "soft", "rough"):
  r = res(f"C_{n}_*.json", lambda x: x["scenario"].startswith("dance"))
  print(line(f"C dance+push      {n:5s}", r), {s: f"{sum(x['ok'] for x in r if x['scenario']==s)}/{sum(1 for x in r if x['scenario']==s)}" for s in sorted({x['scenario'] for x in r})})
for kg in (1, 3, 5):
  print(line(f"D head {kg} kg get-up", res(f"D_{kg}kg_[!d]*.json")), "|",
        line("dance+push", res(f"D_{kg}kg_dance_*.json", lambda x: x["scenario"].startswith("dance"))))
allr = res("[ABCD]_*.json")
print("hardware (all A-D trials): max torque ratio p95 %.2f, max joint speed ratio p95 %.2f, peak ground force p95 %.1f bw" % tuple(
  sorted(x[k] for x in allr)[int(0.95 * (len(allr) - 1))] for k in ("max_torque_ratio", "max_qd_ratio", "peak_ground_force_bw")))
print(open(f"{O}/E_flip/summary.txt").read().strip().replace("\n", "\n").join(["E backflip (hard/soft/rough/roughsoft):\n", ""]) if glob.glob(f"{O}/E_flip/summary.txt") else "E: (none)")
PY
