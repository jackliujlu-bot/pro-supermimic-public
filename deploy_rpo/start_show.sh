#!/bin/bash
# Start the RPO controller in the background (keeps running if the SSH session drops), then drive it
# with:  python3 keypad.py      Stop it with:  bash stop_show.sh
#
# Default = the configuration that passed sim2sim: one tracker for stand / dance / get-up, 3 dances, the
# backflip. Get-up: lying on the back or the front (at power-on or after a fall) -> wait until still ->
# slowly interpolate the joints to the first frame of the matching human get-up clip (getup_back /
# getup_front, chosen from the IMU, no rolling over) -> the tracker plays the clip -> standing pose.
# After 4 failed attempts, or 45 s without standing, the robot goes to damping (--fallback damp). The v3 PPO get-up is
# loaded only to hold the stand when the robot is powered on already upright; as a fallback it is
# reliable only on a hard floor (sim2sim: 53/60 hard, 11/60 on a gym mat), so it is opt-in:
#   bash start_show.sh --fallback v3      (hard floor only)
# A fall during a dance is handled automatically (settle -> get up -> stand).
# Extra arguments are passed to run_rpo.py and override the defaults, e.g.
#   bash start_show.sh --getup-timeout 20
# Robot description: RPO_ROBOT_YAML (default ~/roboparty_deploy/src/inference/robots/rpo/robot.yaml)
cd "$(dirname "$(readlink -f "$0")")"
if [ -f show.pid ] && kill -0 "$(cat show.pid)" 2>/dev/null; then
  echo "controller already running (pid $(cat show.pid)); stop it first: bash stop_show.sh"; exit 1
fi
# roboparty_deploy checkout: RPO_DEPLOY_DIR, else ~/roboparty/roboparty_deploy (factory image), else ~/roboparty_deploy
RD=${RPO_DEPLOY_DIR:-}
for d in "$RD" "$HOME/roboparty/roboparty_deploy" "$HOME/roboparty_deploy"; do
  [ -n "$d" ] && [ -f "$d/install/setup.bash" ] && { RD=$d; break; }
done
YAML=${RPO_ROBOT_YAML:-$RD/src/inference/robots/rpo/robot.yaml}
[ -f "$YAML" ] || { echo "robot.yaml not found: $YAML (set RPO_ROBOT_YAML / RPO_DEPLOY_DIR)"; exit 1; }
# ROS 2 + roboparty_deploy environment (robot_py, and rclpy for the gamepad on /joy), with the same DDS settings
# as the factory joy_node / wifi_joy_bridge so their /joy messages arrive
[ -f /opt/ros/humble/setup.bash ] && source /opt/ros/humble/setup.bash
[ -f "$RD/install/setup.bash" ] && source "$RD/install/setup.bash"
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp RMW_FASTRTPS_USE_QOS_FROM_XML=1
[ -f "$RD/assets/rt_fastdds_profile.xml" ] && export FASTRTPS_DEFAULT_PROFILES_FILE="$RD/assets/rt_fastdds_profile.xml"
python3 -c "import robot_py" 2>/dev/null || { echo "cannot import robot_py: build roboparty_deploy (colcon build) first"; exit 1; }
# the official inference node must not run at the same time (same CAN buses)
if pgrep -f "inference_node" > /dev/null; then
  echo "the official inference_node is running (it shares the CAN buses): stop it first, e.g."
  echo "  screen -S inference_session -X quit; sudo pkill -f inference_node"
  exit 1
fi
P=policies; M=motions
for f in $P/tracker.onnx $P/getup.onnx $P/flip.onnx $P/walk.onnx \
         $M/getup_back.npz $M/getup_front.npz $M/lafan_prone.npz $M/backflip_x.npz; do
  [ -f $f ] || { echo "missing $f"; exit 1; }
done
DANCES="$M/victory_dance_macarena_change_direction_R_001__A321.npz $M/dance_hiphop_hip_hop_iv_R_001__A320.npz $M/dance_latino_jive_sequence_R_002__A312.npz"
RUN=$(date +%Y%m%d_%H%M%S); mkdir -p logs; echo $RUN > current_run; touch cmds.txt
nohup python3 -u run_rpo.py --backend real --robot-yaml "$YAML" --cmd-file cmds.txt \
  --unified $P/tracker.onnx interp $M/getup_back.npz interp $M/getup_front.npz --getup-timeout 45 --joy /joy \
  --getup $P/getup.onnx --v3 --fallback damp --dance $DANCES --flip $P/flip.onnx $M/backflip_x.npz --walk $P/walk.onnx \
  --log logs/run_$RUN.npz "$@" < /dev/null > live_$RUN.log 2>&1 &
echo $! > show.pid
sleep 3
if kill -0 "$(cat show.pid)" 2>/dev/null; then
  echo "controller running (pid $(cat show.pid)), DAMPING. log: live_$RUN.log   keys: python3 keypad.py"
else
  echo "controller exited:"; tail -20 live_$RUN.log; rm -f show.pid; exit 1
fi
