"""Run the dance tracker + auto get-up + backflip on a RoboParty RPO, or dry-run it in MuJoCo
(port of run_g1.py / run_r1.py).

Hardware access: roboparty_deploy's Python SDK (robot_py), see RealBackend. Run on the RPO controller
(Orange Pi 5 Plus / RDK X5) after `source install/setup.bash` of roboparty_deploy, with the official
inference node stopped (one process per CAN bus).

  Read-only probe:  python run_rpo.py --backend real --robot-yaml <roboparty_deploy>/src/inference/robots/rpo/robot.yaml --probe
  Real robot:       bash start_show.sh   (background controller, then python3 keypad.py), see README.md
  Dry run:          python run_rpo.py --backend sim --unified ... --sim-start supine

Keys (stdin + Enter, or one line each appended to --cmd-file; keypad.py sends single keypresses):
  g            engage from DAMPING: get up if lying (interpolate to the get-up clip's start pose, then
               play it), otherwise stand                                     (--keypad: key 4)
  1..9         start dance N (only while standing still)
  5            BACKFLIP when --flip is loaded (only while standing still; replaces dance 5)
  s            stop the dance, return to the stand pose
  q / x        MOTORS OFF (e-stop: motors disabled at once, the robot goes limp; g / A re-enables and engages)    (--keypad: also space / 0)
  p            sim only: 900 N shove on the torso for 0.2 s
Gamepad (--joy /joy; the RPO's Xbox 360 pad via joy_node, or the phone app via wifi_joy_bridge):
  A = engage / get up, X = MOTORS OFF, D-pad up / right / down = dance 1 / 2 / 3, B = stop the dance,
  LB+RB together = backflip. (remote_keys() is the old G1 path and returns 0 here.)

Safety layer (always on):
  * starts in DAMPING; engaging ramps the PD gains from 0 to nominal in 1.0 s
  * stale joint / IMU state (> 0.1 s) or 5 control-loop overruns in a row -> DAMPING
  * getting up without reaching a stable stand for --getup-timeout s -> DAMPING
    (stops endless attempts that could damage the robot); press 'g' to retry
  * non-finite policy output -> DAMPING
  * joint targets are only sanity-clipped to the joint range +/- 1.6 rad (see Q_LO below)
  * on exit: 1 s of damping, then the motors are disabled (the robot goes limp)
"""

from __future__ import annotations

import argparse
import os
import queue
import struct
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rpo_stack import (DEFAULT_Q, KD, KP, NJ, DancePolicy, GetupPolicy, HumanGetup, RobotState, Supervisor,  # noqa: E402
                      projected_gravity)

DT = 0.02
from rpo_stack import P as _PP  # noqa: E402

# RPO position limits from the robot model (rpo_joint_params.json)
from rpo_stack import P as _P  # noqa: E402

# Sanity clip only. The policies were trained WITHOUT clipping their PD targets to the joint range and
# rely on targets somewhat beyond it (e.g. ankle roll/pitch for balance; the joint itself still stops at
# its limit and the torque stays within the motor limit). Clipping at the range removed that balance
# torque and made standing shaky, so only absurd targets are clipped here.
Q_LO = np.array(_P["q_lo"]) - 1.6
Q_HI = np.array(_P["q_hi"]) + 1.6
DAMP_KD = 3.0


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------


class SimBackend:
  """MuJoCo stand-in for the robot (same interface as RealBackend)."""

  def __init__(self, start: str, seed: int = 0):
    import sim2sim as S

    self.S = S
    rng = np.random.default_rng(seed)
    self.sim = S.Sim(rng, randomize=True)
    q, settle = S.initial_pose(start, rng)
    self.sim.set_state(q)
    if settle:
      self.sim.settle_passive(1.5)
    self.cmd = ("damp", None, None, None)
    self.enabled = True
    self.push_left = 0  # sim-only test: script key 'p' = 900 N shove on the torso for 0.2 s

  def read(self):
    return self.sim.state(), time.time(), 0

  def write(self, q_tgt, kp, kd, deadline=None):
    q = self.sim.d.qpos[7:]
    qd = self.sim.d.qvel[6:]
    torso = self.sim.m.body("torso_link").id
    self.sim.d.xfrc_applied[torso, :3] = [900.0, 0.0, 0.0] if self.push_left > 0 else 0.0
    self.push_left = max(0, self.push_left - 1)
    for _ in range(4):
      q = self.sim.d.qpos[7:]
      qd = self.sim.d.qvel[6:]
      tau = self.sim.clip_torque(kp * (q_tgt - q) - kd * qd, qd)
      self.sim.d.ctrl[:] = tau[self.sim.act_j]
      self.S.mujoco.mj_step(self.sim.m, self.sim.d)

  def remote_keys(self):
    return 0

  def disable(self):
    self.enabled = False

  def enable(self):
    self.enabled = True


class RealBackend:
  """RoboParty RPO through the official roboparty_deploy Python SDK (robot_py.RobotInterface).

  robot_py reads src/inference/robots/rpo/robot.yaml and already does everything hardware specific:
  CAN buses / DM motor models, motor signs and zero offsets, the parallel-linkage ankle (decouple_rpo:
  the policy's serial ankle_pitch / ankle_roll targets and gains are mapped to the two ankle motors),
  and the IMU extrinsic. Joint vectors are in the logical (MJCF) order = rpo_joint_params.json order.
  PD runs inside the DM drivers (MIT mode); each 20 ms policy tick the target is re-sent SEND_PER_TICK
  times (the official inference node also sends at 250 Hz).
  """

  SEND_PER_TICK = 5

  def __init__(self, robot_yaml: str):
    import robot_py  # built by roboparty_deploy (colcon build; source install/setup.bash)

    self.r = robot_py.RobotInterface(robot_yaml)
    self.r.init_motors()
    self.enabled = True
    t0 = time.time()
    while True:  # IMU cache starts at zeros: wait for the first valid quaternion
      self.r.read_imu()
      q = np.array(self.r.get_quat())
      if np.linalg.norm(q) > 0.5:
        break
      if time.time() - t0 > 3.0:
        raise RuntimeError("no IMU data after 3 s (check /dev/ttyUSB0 and robot.yaml imu section)")
      time.sleep(0.01)
    self.r.read_joints()
    self.stamp = time.time()

  def read(self):
    self.r.read_joints()
    self.r.read_imu()
    self.stamp = time.time()
    q = np.array(self.r.get_joint_q(), dtype=np.float64)
    qd = np.array(self.r.get_joint_vel(), dtype=np.float64)
    quat = np.array(self.r.get_quat(), dtype=np.float64)  # w x y z, body frame (extrinsic applied)
    gyro = np.array(self.r.get_ang_vel(), dtype=np.float64)
    return RobotState(quat=quat / np.linalg.norm(quat), gyro=gyro, q=q, qd=qd), self.stamp, 0

  def write(self, q_tgt, kp, kd, deadline=None):
    """Send now, then re-send SEND_PER_TICK-1 times spread over the time left in this tick (until `deadline`,
    time.time() based). The old fixed 4 x 3.2 ms of sleeps plus ~11 ms of tracker inference made every engaged
    tick ~25 ms > 20 ms -> the overrun watchdog damped 0.1 s after engaging (found on the robot 2026-12-04)."""
    # robot_py requires kp > 0: damping mode uses a tiny kp toward the current pose
    kp = np.maximum(np.asarray(kp, dtype=np.float64), 1e-3)
    p, v, kd = [float(x) for x in q_tgt], [0.0] * NJ, [float(x) for x in kd]
    kp = [float(x) for x in kp]
    self.r.apply_action(p, v, kp, kd, [])
    if deadline is None:
      deadline = time.time() + DT * 0.6
    for i in range(1, self.SEND_PER_TICK):
      gap = (deadline - time.time()) / (self.SEND_PER_TICK - i)
      if gap <= 0.0005:
        break
      time.sleep(gap)
      self.r.apply_action(p, v, kp, kd, [])

  def remote_keys(self) -> int:
    return 0  # gamepad: use the keyboard / keypad on the controller (see README)

  def disable(self):
    """Motors OFF (gamepad X): the drivers stop producing torque at once and the robot goes limp, exactly like the
    official node's X. Joint reads fail while disabled (robot_py: 'Motors are not initialized')."""
    if self.enabled:
      self.r.deinit_motors()
      self.enabled = False

  def enable(self):
    if not self.enabled:
      self.r.init_motors()
      self.enabled = True
      time.sleep(0.05)

  def shutdown(self, q_now):  # noqa: D401
    """1 s of damping, then disable the motors (the robot goes limp: hold it or have it on the floor)."""
    if not self.enabled:
      return
    for _ in range(50):
      self.write(q_now, np.zeros(NJ), np.full(NJ, DAMP_KD))
      time.sleep(0.02)
    self.r.deinit_motors()
    self.enabled = False


def probe(robot_yaml: str, seconds: float = 3.0):
  """Read-only: print what the RPO reports. Motors are initialised (enabled) but never commanded."""
  import robot_py
  from rpo_stack import JOINT_NAMES

  r = robot_py.RobotInterface(robot_yaml)
  r.init_motors()
  try:
    t0 = time.time()
    while time.time() - t0 < seconds:
      r.read_joints()
      r.read_imu()
      time.sleep(0.02)
    q, qd = np.array(r.get_joint_q()), np.array(r.get_joint_vel())
    quat, gyro = np.array(r.get_quat()), np.array(r.get_ang_vel())
    print("quat wxyz", np.round(quat, 3), "gravity_b", np.round(projected_gravity(quat / np.linalg.norm(quat)), 3),
          "gyro", np.round(gyro, 3))
    for n, a, b, d in zip(JOINT_NAMES, q, qd, DEFAULT_Q):
      print(f"  {n:28s} q={a:+.3f}  qd={b:+.3f}  (stand {d:+.3f})")
  finally:
    r.deinit_motors()


R1, L1, START, SELECT, R2, L2, F1, F2, A, B, X, Y, UP, RIGHT, DOWN, LEFT = (1 << i for i in range(16))


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------


def _implausible(q, margin=0.35):
  """Joints reading outside their mechanical range by more than `margin` rad (2026-12-05: after a reboot the left
  hip read roll -2.93 / pitch -2.50; engaging drove that leg ~2.4 rad and four can0 motors went offline)."""
  return [(_P["joint_names"][i], round(float(q[i]), 2)) for i in range(NJ)
          if q[i] < _P["q_lo"][i] - margin or q[i] > _P["q_hi"][i] + margin]


def stdin_reader(qu: queue.Queue):
  for line in sys.stdin:
    qu.put(line.strip().lower())


def file_reader(path: str, qu: queue.Queue):
  """Follow a command file like tail -f: each new non-empty line is one command (old lines are skipped)."""
  open(path, "a").close()
  with open(path) as f:
    f.seek(0, 2)
    while True:
      line = f.readline()
      if not line:
        time.sleep(0.02)
        continue
      if line.strip():
        qu.put(line.strip().lower())


JOY_HELP = ("gamepad / phone app (/joy, Xbox layout): A = engage / get up, X = MOTORS OFF, D-pad up / right / down = "
            "dance 1 / 2 / 3, B = stop the dance, LB+RB together = backflip, Y = walk <-> stand/dance (with --walk; "
            "walking: right stick (or left stick up/down) = forward/back, right stick left/right = sideways, "
            "left stick left/right or LT/RT = turn)")
JOY = {"ax": None, "t": 0.0}  # latest /joy axes for walking (read by the control loop)


def joy_walk_cmd(ax, dead=0.1):
  """Walking velocity from the Xbox axes, the same mapping as roboparty_inference (blind.yaml clip_cmd):
  right stick up/down (axes[4]) = vx, right stick left/right (axes[3]) = vy, LT / RT (axes[2] / axes[5], rest +1,
  pressed -1) or left stick left/right (axes[0]) = yaw rate. Left stick up/down (axes[1]) also drives vx when the right
  stick is centred (real robot 2026-12-06: the operator used the left stick and the robot stood still)."""
  ax = list(ax) + [0.0] * (8 - len(ax))
  dz = lambda v: 0.0 if abs(v) < dead else v  # noqa: E731
  vx = dz(ax[4]) * 0.8 if abs(dz(ax[4])) > 0 else dz(ax[1]) * 0.8  # right stick, or left stick up/down
  vy = dz(ax[3]) * 0.4
  wz = dz(ax[0]) * 0.8
  if ax[2] < 0:
    wz = -ax[2] * 0.8
  elif ax[5] < 0:
    wz = ax[5] * 0.8
  return vx, vy, wz


def joy_reader(topic: str, qu: queue.Queue):
  """Gamepad through ROS 2 /joy (the RPO's joy_node for the Xbox 360 pad, and wifi_joy_bridge for the phone app;
  both use the Xbox layout: buttons A0 B1 X2 Y3 LB4 RB5, D-pad axes 6 (left +1 / right -1) and 7 (up +1 / down -1)).
  Rising edges become the same commands as the keyboard. X = motors OFF (the phone app's E-STOP pulses X)."""
  try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Joy
  except Exception as e:  # noqa: BLE001
    print(f"[joy] gamepad disabled (no ROS 2 / rclpy: {e})", flush=True)
    return
  try:  # keep Ctrl-C / SIGINT for the control loop (rclpy would otherwise swallow it)
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
  except Exception:
    rclpy.init(args=None)
  node = Node("rpo_supermimic_joy")
  last = {"b": [0] * 12, "dpad": (0, 0)}

  def on_joy(m):
    b = list(m.buttons) + [0] * (12 - len(m.buttons))
    prev = last["b"]
    up = lambda i: b[i] == 1 and prev[i] != 1  # noqa: E731
    out = []
    if b[2] == 1:  # X pressed -> motors off (disable, limp)
      if prev[2] != 1:
        out.append("x")
    if up(0):
      out.append("g")
    if up(1):
      out.append("s")
    if up(3):
      out.append("w")
    if b[4] == 1 and b[5] == 1 and not (prev[4] == 1 and prev[5] == 1):
      out.append("5")
    ax = list(m.axes) + [0.0] * (8 - len(m.axes))
    dp = (int(round(ax[6])), int(round(ax[7])))
    if dp != last["dpad"]:
      if dp == (0, 1):
        out.append("1")
      elif dp == (-1, 0):
        out.append("2")
      elif dp == (0, -1):
        out.append("3")
    last["b"], last["dpad"] = b, dp
    JOY["ax"], JOY["t"] = list(m.axes), time.time()
    for c in out:
      print(f"[joy] {c}", flush=True)
      qu.put(c)

  qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
  node.create_subscription(Joy, topic, on_joy, qos)
  print(f"[joy] listening on {topic}: {JOY_HELP}", flush=True)
  try:
    rclpy.spin(node)
  except Exception:  # noqa: BLE001
    pass


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--backend", choices=("real", "sim"), required=True)
  ap.add_argument("--probe", action="store_true", help="real only: read-only check of the robot (no commands), then exit")
  ap.add_argument("--robot-yaml", default=os.path.expanduser("~/roboparty_deploy/src/inference/robots/rpo/robot.yaml"))
  ap.add_argument("--getup", default=None, help="v3 PPO get-up ONNX (required without --unified; "
                  "with --unified only used if --v3 is given)")
  ap.add_argument("--v3", action="store_true", help="unified mode: also use the v3 policy (fallback / upright boot)")
  ap.add_argument("--dance", nargs="*", default=[])
  ap.add_argument("--getup-timeout", type=float, default=30.0)
  ap.add_argument("--fallback", choices=("v3", "damp"), default=None,
                  help="what to do when the human-style get-up fails: v3 PPO get-up, or damping "
                       "(default: damp on the real robot, v3 in sim)")
  ap.add_argument("--human-tilt", type=float, default=None,
                  help="use the human-style get-up only within this angle of its lying pose (180 = always)")
  ap.add_argument("--human", nargs="+", metavar="SETTLE TRACK CLIP", default=None,
                  help="human-style get-up routines, triples of: settle policy ONNX, tracker ONNX of the "
                       "get-up clip, the clip .npz (e.g. one triple for supine, one for prone)")
  ap.add_argument("--unified", nargs="+", default=None, metavar="TRACKER_ONNX SETTLE_ONNX GETUP_CLIP",
                  help="RECOMMENDED: one SuperMimic tracker for get-up, standing and dancing: TRACKER_ONNX then "
                       "one or more pairs SETTLE GETUP_CLIP, e.g. 'interp motions/getup_back.npz interp "
                       "motions/getup_front.npz': lying -> wait until still -> slowly interpolate the joints to the "
                       "first frame of the clip for the side the robot lies on (from the IMU) -> play the clip. "
                       "(SETTLE may instead be a settle-policy ONNX: the older settle-then-track get-up.) "
                       "--dance then takes motion clips (.npz) instead of per-dance ONNX files")
  ap.add_argument("--keypad", action="store_true",
                  help="operator mode (unified only): keys 1..N = dance N (only while standing idle), "
                       "4 or G = get up / engage (only while damped), anything during a dance or get-up is "
                       "ignored, a fall -> damping until the get-up key (no automatic get-up). Damping (x, space, 0) "
                       "always works. start_show.sh does NOT use this mode.")
  ap.add_argument("--flip", nargs=2, default=None, metavar=("FLIP_ONNX", "FLIP_CLIP"),
                  help="unified only: backflip policy + its transition clip; key 5 = backflip (only while standing still)")
  ap.add_argument("--walk", default="", metavar="WALK_ONNX",
                  help="unified only: blind walking policy (policy_blind_still.onnx). Y / key w = switch walking <-> "
                       "stand/dance; walking speed from the gamepad sticks or 'v VX VY WZ' lines")
  ap.add_argument("--no-heading-hold", action="store_true", help="walking: no IMU yaw hold while going straight")
  ap.add_argument("--joy", default="", metavar="TOPIC",
                  help="also take commands from a gamepad on this ROS 2 Joy topic (e.g. /joy). " + JOY_HELP)
  ap.add_argument("--cmd-file", default="", help="also read commands from this file, one per line "
                  "(appended by keypad.py; lines already in the file at startup are ignored)")
  ap.add_argument("--sim-start", default="supine")
  ap.add_argument("--script", default="", help="sim only: scripted keys 't:key,t:key' e.g. '0:g,12:1'")
  ap.add_argument("--duration", type=float, default=0, help="sim only: stop after N s")
  ap.add_argument("--diag", action="store_true", help="print supervisor diagnostics every second")
  ap.add_argument("--log", default="", help="save every RUN tick (q, qd, quat, gyro, target, mode) to this .npz")
  a = ap.parse_args()
  if a.probe:
    probe(a.robot_yaml)
    return
  if a.fallback is None:
    a.fallback = "damp" if a.backend == "real" else "v3"
  if a.human_tilt is None:  # unified stack: human-style get-up from every fallen pose by default
    a.human_tilt = 180.0 if a.unified else 45.0

  if a.unified:
    from unified import build_unified, load_clip, unified_pairs
    dances = {str(i + 1): p for i, p in enumerate(a.dance)}
    for k, p in dances.items():
      print(f"[dance {k}] {os.path.basename(p)}  {len(load_clip(p)['q']) * DT:.1f}s")
  else:
    dances = {str(i + 1): DancePolicy(p) for i, p in enumerate(a.dance)}
    for k, p in zip(dances, a.dance):
      print(f"[dance {k}] {os.path.basename(p)}  {dances[k].num_frames * DT:.1f}s")

  walk_pol = None
  if a.walk:
    from walk import WalkPolicy, WalkSupervisor
    walk_pol = WalkPolicy(a.walk)

  def make_sup():
    if a.unified:
      sup = build_unified(a.getup if a.v3 else None, a.unified[0], unified_pairs(a.unified), dances, dt=DT,
                          human_tilt_deg=a.human_tilt, fallback=a.fallback, manual_getup=a.keypad,
                          flip=tuple(a.flip) if a.flip else None)
      if walk_pol is not None:
        walk_pol.buf = None
        sup = WalkSupervisor(sup, walk_pol, heading_hold=not a.no_heading_hold)
      return sup
    human = HumanGetup(*a.human, max_tilt_deg=a.human_tilt) if a.human else None
    return Supervisor(GetupPolicy(a.getup), dances, dt=DT, human=human)

  sup = make_sup()
  be = RealBackend(a.robot_yaml) if a.backend == "real" else SimBackend(a.sim_start, seed=int(os.environ.get("SIM_SEED", "0")))

  keys: queue.Queue = queue.Queue()
  script = []
  if a.backend == "sim" and a.script:
    script = sorted((float(t), k) for t, k in (x.split(":") for x in a.script.split(",")))
  else:
    threading.Thread(target=stdin_reader, args=(keys,), daemon=True).start()
  if a.cmd_file:
    threading.Thread(target=file_reader, args=(a.cmd_file, keys), daemon=True).start()
  if a.joy:
    threading.Thread(target=joy_reader, args=(a.joy, keys), daemon=True).start()

  print("[run] DAMPING. 'g' (keypad: 4) = engage / get up, 1..9 = dance, 5 = backflip (if loaded), x = MOTORS OFF.")
  import signal

  def _term(*_):
    raise KeyboardInterrupt

  signal.signal(signal.SIGTERM, _term)
  log = {"t": [], "mode": [], "sup": [], "q": [], "qd": [], "quat": [], "gyro": [], "tgt": []}
  s = None
  try:
    _loop(a, be, sup, make_sup, dances, keys, script, log)
  except KeyboardInterrupt:
    print("[run] stop requested")
  finally:
    if a.log:
      np.savez(a.log, **{k: np.array(v) for k, v in log.items()})
      print("[run] log ->", a.log)
    if a.backend == "real" and be.enabled:
      s, _, _ = be.read()
      be.shutdown(s.q)
      print("[run] damped and handed back; exit")


def _loop(a, be, sup, make_sup, dances, keys, script, log):
  mode = "DAMP"
  engaged_t = 0.0
  getup_since = None
  overruns = 0
  slow = 0
  last_keys = 0
  dance_cycle = 0
  t_start = time.time()
  sim_t = 0.0
  while True:
    tick = time.time()
    now = sim_t if a.backend == "sim" else tick - t_start
    if mode == "OFF":  # motors disabled: no joint data; keep the last state, nothing is sent
      stamp = tick
    else:
      s, stamp, _ = be.read()
    # ---- inputs
    cmds = []
    while not keys.empty():
      cmds.append(keys.get())
    while script and script[0][0] <= now:
      cmds.append(script.pop(0)[1])
    if a.backend == "real":
      rk = be.remote_keys()
      pressed = rk & ~last_keys
      last_keys = rk
      if ((rk & L2) and (rk & B)) or (rk & R2):  # R2 = emergency damping (same as soup7 deploy)
        if mode != "DAMP":
          cmds.append("x")
      if pressed & (START | A):
        cmds.append("g")
      if a.keypad:
        for btn, k in ((UP, "1"), (RIGHT, "2"), (DOWN, "3"), (LEFT, "4")):
          if pressed & btn:
            cmds.append(k)
      elif pressed & R1 and dances:
        dance_cycle = dance_cycle % len(dances) + 1
        cmds.append(str(dance_cycle))
      if pressed & L1 and not a.keypad:
        cmds.append("s")
    if a.keypad:  # operator keypad: 4 = get up (engage), 1..N = dance, everything else while busy = ignored
      cmds = [("g" if c == "4" else c) for c in cmds]
      cmds = [("x" if c in (" ", "space", "0") else c) for c in cmds]
    if a.backend == "sim" and "p" in cmds:
      be.push_left = 10
      print(f"[{now:6.2f}] (sim) shove 900 N")
    if mode == "RUN" and hasattr(sup, "set_cmd"):
      if JOY["ax"] is not None and time.time() - JOY["t"] < 0.5:
        sup.set_cmd(*joy_walk_cmd(JOY["ax"]))
    for c in cmds:
      if c.startswith("v ") or c.startswith("v\t"):
        try:
          vx, vy, wz = (float(x) for x in c.split()[1:4])
          if hasattr(sup, "set_cmd"):
            sup.set_cmd(vx, vy, wz, now=time.time() + (1e6 if a.backend == "sim" else 0.0))
        except ValueError:
          print(f"[{now:6.2f}] bad velocity command {c!r} (want: v VX VY WZ)")
        continue
      if c == "w":
        if not hasattr(sup, "toggle_walk"):
          print(f"[{now:6.2f}] walk ignored (no --walk policy loaded)")
        elif mode != "RUN":
          print(f"[{now:6.2f}] walk ignored (damped: press A / g first)")
        else:
          print(f"[{now:6.2f}] walk: {sup.toggle_walk(s)}")
        continue
      if c == "5":
        if mode == "RUN" and getattr(sup, "flip_pol", None) is not None and sup.request_flip(s):
          print(f"[{now:6.2f}] BACKFLIP: started")
        else:
          print(f"[{now:6.2f}] backflip ignored ({'no flip policy loaded' if getattr(sup, 'flip_pol', None) is None else ('damped' if mode == 'DAMP' else 'not standing still')})")
        continue
      if a.keypad and c == "g" and mode == "RUN":
        print(f"[{now:6.2f}] get-up key ignored ({'getting up' if sup.recovering() else 'standing / dancing'})")
        continue
      if a.keypad and c in dances and mode == "RUN" and not sup.idle:
        print(f"[{now:6.2f}] dance {c} ignored (busy: {sup.tl.cur_label if len(sup.tl.q) else sup.mode})")
        continue
      if a.keypad and c in dances and mode == "DAMP":
        print(f"[{now:6.2f}] dance {c} ignored (damped: press 4 to get up first)")
        continue
      if a.keypad and c == "s":
        continue
      if c == "g" and mode == "OFF":  # re-enable the motors (damping), then the normal engage below
        be.enable()
        s, stamp, _ = be.read()
        mode = "DAMP"
        print(f"[{now:6.2f}] motors re-enabled")
      if c in ("q", "x"):
        if mode != "OFF":
          be.disable()
          mode = "OFF"
          print(f"[{now:6.2f}] MOTORS OFF (X): disabled, limp. press A / g to enable and engage")
        continue
      elif c == "g" and mode == "DAMP" and a.backend == "real" and _implausible(s.q):
        print(f"[{now:6.2f}] ENGAGE REFUSED: joint readings outside the mechanical range (encoder / zero problem?): "
              f"{_implausible(s.q)}  -> check the robot, power-cycle the motors, run --probe")
      elif c == "g" and mode == "DAMP":
        mode = "RUN"
        engaged_t = now
        sup = make_sup()
        getup_since = now
        print(f"[{now:6.2f}] ENGAGED (get-up/stand policy)")
      elif c in dances and mode == "RUN":
        ok = sup.request_dance(c, s)
        print(f"[{now:6.2f}] dance {c}: {'started' if ok else 'refused (not standing stably yet)'}")
        if not ok and hasattr(sup, "diag"):
          print("         ", sup.diag(s))
      elif c == "s" and mode == "RUN":
        if sup.stop_dance():
          print(f"[{now:6.2f}] dance stopped -> stand")
    # ---- watchdogs
    if a.backend == "real" and mode == "RUN" and _implausible(s.q, margin=0.6):
      print(f"[safety] implausible joint reading {_implausible(s.q, margin=0.6)} -> DAMPING")
      mode = "DAMP"
    if a.backend == "real" and mode == "RUN" and tick - stamp > 0.1:
      print("[safety] stale lowstate -> DAMPING")
      mode = "DAMP"
    # ---- control
    if mode == "RUN":
      n_ev = len(sup.events)
      tgt = sup.step(s)
      if getattr(sup, "wants_damp", False):
        if a.keypad and sup.events and sup.events[-1][1].startswith("fall_detected"):
          print(f"[{now:6.2f}] FELL -> DAMPING. press 4 to get up")
        else:
          print(f"[{now:6.2f}] human-style get-up failed ({sup.events[-1][1]}) -> DAMPING (fallback=damp)")
        mode = "DAMP"
        tgt = s.q.copy()
      if not np.all(np.isfinite(tgt)):
        print(f"[safety] non-finite policy output -> DAMPING")
        mode = "DAMP"
        tgt = s.q.copy()
      tgt = np.clip(tgt, Q_LO, Q_HI)
      for _, ev in sup.events[n_ev:]:
        if not ev.startswith("ref:"):
          print(f"[{now:6.2f}] {ev}")
      if a.diag and hasattr(sup, "diag") and abs(now - round(now)) < DT / 2:
        print(f"[{now:6.2f}] diag {sup.diag(s)}")
      if sup.recovering():  # getting up (any stage): must reach a stable stand within the timeout
        if sup.stable_ticks > 0:
          getup_since = now
        elif getup_since is not None and now - getup_since > a.getup_timeout:
          print(f"[safety] no stable stand for {a.getup_timeout}s -> DAMPING")
          mode = "DAMP"
      else:
        getup_since = now
      if mode == "RUN":
        ramp = min(1.0, (now - engaged_t) / 1.0)
        be.write(tgt, KP * ramp, KD * max(ramp, 0.3), deadline=tick + DT * 0.85)
      if a.log:
        wm = getattr(sup, "wmode", "MIMIC")
        sm = {"SETTLE": 1, "TRACK": 2, "GETUP": 3, "DANCE": 4}.get(sup.mode, 0) if wm == "MIMIC" else \
          {"TO_WALK": 5, "FADE_IN": 6, "WALK": 7, "STOPPING": 8, "FADE_OUT": 9}[wm]
        log.setdefault("cmd", []).append(np.array(getattr(sup, "cmd_eff", np.zeros(3)), dtype=np.float64))
        for k, v in (("t", now), ("mode", 1), ("sup", sm),
                     ("q", s.q), ("qd", s.qd), ("quat", s.quat), ("gyro", s.gyro), ("tgt", tgt)):
          log[k].append(v)
        if a.backend == "sim":
          log.setdefault("pos", []).append(be.sim.d.qpos[:3].copy())
    if mode == "DAMP":
      be.write(s.q, np.zeros(NJ), np.full(NJ, DAMP_KD), deadline=tick + DT * 0.85)
    # ---- timing
    if a.backend == "sim":
      sim_t += DT
      if a.duration and sim_t >= a.duration:
        break
    else:
      el = time.time() - tick
      # a few ticks a little over 20 ms are harmless (the drivers hold the last target); damp only on a real stall:
      # 3 ticks in a row > 40 ms, or 25 ticks in a row > 20 ms (2026-12-06: one 5 x >20 ms burst during a walk
      # hand-over damped a standing robot)
      slow = slow + 1 if el > 2 * DT else 0
      overruns = overruns + 1 if el > DT else 0
      if slow >= 3 or overruns >= 25:
        slow = 0
        print("[safety] control loop overrun -> DAMPING")
        mode = "DAMP"
        overruns = 0
      time.sleep(max(0.0, DT - el))
  if a.backend == "sim":
    sim = be.sim
    print(f"[sim] end: mode={mode}/{sup.mode} pelvis_z={sim.pelvis_z:.3f} events={sup.events}")
  return sup


if __name__ == "__main__":
  main()
