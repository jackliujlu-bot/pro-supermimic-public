"""RoboParty RPO (roboto_origin, 23 DoF, fixed head, no hands) for mjlab.

PD gains and the standing pose are the official ones from roboparty_inference
robots/rpo/configs/*.yaml (kp/kd, joint_default_angle); the real robot runs them unchanged.
Motors (roboparty_motors dm_motor_driver: motor_model 1 = DM10010L-48V, 0 = DM4340P-48V):
  DM10010L-48V  hips, knees, waist   rated 40 N*m, peak 120 N*m, no-load 200 rpm = 20.9 rad/s
  DM4340P-48V   ankles, arms         rated  9 N*m, peak  27 N*m, no-load 100 rpm = 10.5 rad/s
The ankle is a parallel linkage (two DM4340P); roboparty_inference decouples it, so the policy
works in serial ankle_pitch / ankle_roll joint space. We keep the official MJCF joint limit
(27 N*m per ankle joint), which is conservative for pitch.
MJCF: rpolab/assets/rpo_sm.xml (tools/build_rpo_xml.py: primitive collisions + fixed head + hand frames).
"""
from copy import deepcopy
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

RPO_XML = Path(__file__).parent / "assets" / "rpo_sm.xml"

# head mass is unknown (user: fixed head, <= 5 kg); nominal 2 kg in the XML, randomized in training
HEAD_MASS_RANGE = (0.8, 5.0)


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(RPO_XML))


ARM_10010 = 0.02   # reflected rotor inertia estimates (kg m^2); not published
ARM_4340 = 0.012

HIP = BuiltinPositionActuatorCfg(target_names_expr=(".*_thigh_yaw_joint", ".*_thigh_roll_joint", ".*_thigh_pitch_joint"),
                                 stiffness=100.0, damping=3.3, effort_limit=120.0, armature=ARM_10010)
KNEE = BuiltinPositionActuatorCfg(target_names_expr=(".*_knee_joint",),
                                  stiffness=150.0, damping=5.0, effort_limit=120.0, armature=ARM_10010)
WAIST = BuiltinPositionActuatorCfg(target_names_expr=("torso_joint",),
                                   stiffness=150.0, damping=5.0, effort_limit=120.0, armature=ARM_10010)
ANKLE = BuiltinPositionActuatorCfg(target_names_expr=(".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
                                   stiffness=40.0, damping=2.0, effort_limit=27.0, armature=ARM_4340)
SHOULDER = BuiltinPositionActuatorCfg(target_names_expr=(".*_arm_pitch_joint", ".*_arm_roll_joint", ".*_arm_yaw_joint"),
                                      stiffness=40.0, damping=2.0, effort_limit=27.0, armature=ARM_4340)
ELBOW = BuiltinPositionActuatorCfg(target_names_expr=(".*_elbow_pitch_joint",),
                                   stiffness=30.0, damping=1.5, effort_limit=27.0, armature=ARM_4340)
FOREARM = BuiltinPositionActuatorCfg(target_names_expr=(".*_elbow_yaw_joint",),
                                     stiffness=20.0, damping=1.0, effort_limit=27.0, armature=ARM_4340)
ACTUATORS = (HIP, KNEE, WAIST, ANKLE, SHOULDER, ELBOW, FOREARM)

# no-load speed (rad/s) per target expression, used by the DC motor (torque-speed) model
VEL_LIMIT = {
  ".*_thigh_yaw_joint": 20.9, ".*_thigh_roll_joint": 20.9, ".*_thigh_pitch_joint": 20.9,
  ".*_knee_joint": 20.9, "torso_joint": 20.9,
  ".*_ankle_pitch_joint": 10.5, ".*_ankle_roll_joint": 10.5,
  ".*_arm_pitch_joint": 10.5, ".*_arm_roll_joint": 10.5, ".*_arm_yaw_joint": 10.5,
  ".*_elbow_pitch_joint": 10.5, ".*_elbow_yaw_joint": 10.5,
}
# rated (continuous) torque per expression, for the torque-margin rewards
RATED = {k: (40.0 if v > 15 else 9.0) for k, v in VEL_LIMIT.items()}

# official joint_default_angle (roboparty_inference robots/rpo/configs/default.yaml)
HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.745),
  joint_pos={".*_thigh_pitch_joint": -0.1, ".*_knee_joint": 0.3, ".*_ankle_pitch_joint": -0.2,
             ".*_arm_pitch_joint": 0.18, "left_arm_roll_joint": 0.06, "right_arm_roll_joint": -0.06,
             ".*_elbow_pitch_joint": 0.78},
  joint_vel={".*": 0.0},
)

FOOT = r"^(left|right)_foot_collision$"
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",), contype=1, conaffinity=1,
  condim={FOOT: 3, ".*_collision": 1}, priority={FOOT: 1, ".*": 0}, friction={FOOT: (0.6,)},
)

ARTICULATION = EntityArticulationInfoCfg(actuators=ACTUATORS, soft_joint_pos_limit_factor=0.9)


def get_rpo_robot_cfg() -> EntityCfg:
  return EntityCfg(init_state=deepcopy(HOME_KEYFRAME), collisions=(deepcopy(FULL_COLLISION),),
                   spec_fn=get_spec, articulation=deepcopy(ARTICULATION))


RPO_ACTION_SCALE: dict[str, float] = {}
for _a in ACTUATORS:
  for _n in _a.target_names_expr:
    RPO_ACTION_SCALE[_n] = 0.25 * _a.effort_limit / _a.stiffness

def head_events() -> dict:
  """Unknown fixed-head mass (user: <= 5 kg): mass and COM of head_link randomized per env."""
  from mjlab.envs.mdp import dr as _dr
  from mjlab.managers.event_manager import EventTermCfg as _E
  from mjlab.managers.scene_entity_config import SceneEntityCfg as _S
  from rpolab.robot import HEAD_MASS_RANGE
  return {
    "head_mass": _E(mode="startup", func=_dr.body_mass,
                    params={"asset_cfg": _S("robot", body_names=("head_link",)), "operation": "abs",
                            "ranges": HEAD_MASS_RANGE}),
    "head_com": _E(mode="startup", func=_dr.body_com_offset,
                   params={"asset_cfg": _S("robot", body_names=("head_link",)), "operation": "add",
                           "ranges": {0: (-0.03, 0.03), 1: (-0.01, 0.01), 2: (-0.03, 0.03)}}),
  }
