"""Write deploy_rpo/rpo_joint_params.json from the training config (rpolab.robot), so the deploy
stack uses exactly the gains / action scale / default pose / limits the policies were trained with.

Joint order = MJCF order = roboparty_inference robots/rpo/robot.yaml logical order
(left leg 6, right leg 6, torso, left arm 5, right arm 5); robot_py maps it to the motors.
"""
import json
import re
import sys

from mjlab.entity import Entity
from rpolab.robot import ACTUATORS, HOME_KEYFRAME, RPO_ACTION_SCALE, VEL_LIMIT, get_rpo_robot_cfg

out = sys.argv[1]
m = Entity(get_rpo_robot_cfg()).spec.compile()
names = [m.joint(i).name for i in range(1, m.njnt)]


def pick(table, n):
  v = [val for pat, val in table.items() if re.fullmatch(pat, n)]
  assert len(v) == 1, (n, v)
  return v[0]


def act(n):
  a = [a for a in ACTUATORS if any(re.fullmatch(e, n) for e in a.target_names_expr)]
  assert len(a) == 1, n
  return a[0]


P = {
  "joint_names": names,
  "kp": [act(n).stiffness for n in names],
  "kd": [act(n).damping for n in names],
  "effort": [act(n).effort_limit for n in names],
  "action_scale": [pick(RPO_ACTION_SCALE, n) for n in names],
  "default_q": [next((v for p, v in HOME_KEYFRAME.joint_pos.items() if re.fullmatch(p, n)), 0.0) for n in names],
  "q_lo": [float(m.jnt_range[m.joint(n).id, 0]) for n in names],
  "q_hi": [float(m.jnt_range[m.joint(n).id, 1]) for n in names],
  "vel_limit": [pick(VEL_LIMIT, n) for n in names],
}
# must match roboparty_inference robots/rpo/robot.yaml (23 motors, urdf2motor identity)
assert len(names) == 23 and names[12] == "torso_joint" and names[0] == "left_thigh_yaw_joint", names
json.dump(P, open(out, "w"), indent=1)
for k in ("kp", "kd", "action_scale", "default_q", "vel_limit"):
  print(k, [round(x, 3) for x in P[k]])
