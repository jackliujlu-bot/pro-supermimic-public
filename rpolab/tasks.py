"""Register RPO tasks: Mjlab-Tracking-Flat-RoboParty-RPO and SuperMimic-GenCoord-RPO.

Both mirror the G1 versions (mjlab tracking config / supermimic gencoord_env_cfg) with RPO
bodies; observations, rewards and the SuperMimic world model are unchanged.
"""
import mjlab.tasks  # noqa: F401  (registers the G1 tasks whose RL configs we reuse)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import list_tasks, load_rl_cfg, register_mjlab_task
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.tasks import env_cfgs as smc

from rpolab.robot import RPO_ACTION_SCALE, get_rpo_robot_cfg

BODY_NAMES = (
  "base_link",
  "left_thigh_pitch_link", "left_knee_link", "left_ankle_roll_link",
  "right_thigh_pitch_link", "right_knee_link", "right_ankle_roll_link",
  "torso_link",
  "left_arm_roll_link", "left_elbow_pitch_link", "left_hand_link",
  "right_arm_roll_link", "right_elbow_pitch_link", "right_hand_link",
)
EE_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link", "left_hand_link", "right_hand_link")


def rpo_flat_tracking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_env_cfg()
  cfg.scene.entities = {"robot": get_rpo_robot_cfg()}
  cfg.scene.sensors = (ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    fields=("found", "force"), reduce="none", num_slots=1, history_length=4),)
  act = cfg.actions["joint_pos"]
  assert isinstance(act, JointPositionActionCfg)
  act.scale = RPO_ACTION_SCALE
  mc = cfg.commands["motion"]
  assert isinstance(mc, MotionCommandCfg)
  mc.anchor_body_name = "torso_link"
  mc.body_names = BODY_NAMES
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = r"^(left|right)_foot_collision$"
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.terminations["ee_body_pos"].params["body_names"] = EE_BODIES
  cfg.viewer.body_name = "torso_link"
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    mc.pose_range = {}
    mc.velocity_range = {}
    mc.sampling_mode = "start"
  return cfg


def rpo_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """supermimic.tasks.env_cfgs.gencoord_env_cfg with the RPO base config."""
  cfg = rpo_flat_tracking_env_cfg(play=play)
  cfg.commands["motion"].anchor_body_name = "base_link"
  cfg.observations["actor"] = smc._sensor_actor_group()
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(func=smc.root_pos),
      "root_ori": ObservationTermCfg(func=smc.root_ori),
      "joint_pos": ObservationTermCfg(func=smc.joint_pos),
      "root_lin_vel": ObservationTermCfg(func=smc.root_lin_vel),
      "root_ang_vel": ObservationTermCfg(func=smc.root_ang_vel),
      "joint_vel": ObservationTermCfg(func=smc.joint_vel),
    },
    concatenate_terms=True, enable_corruption=False)
  cfg.observations["goal"] = smc._goal_obs_group()
  cfg.events = {k: v for k, v in cfg.events.items() if k in {"foot_friction", "base_com", "encoder_bias"}}
  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["joint_limit"].weight = -2.0
  cfg.terminations.pop("ee_body_pos", None)
  return cfg


_G1_TRACK = "Mjlab-Tracking-Flat-Unitree-G1"
if "Mjlab-Tracking-Flat-RoboParty-RPO" not in list_tasks():
  register_mjlab_task(task_id="Mjlab-Tracking-Flat-RoboParty-RPO", env_cfg=rpo_flat_tracking_env_cfg(),
                      play_env_cfg=rpo_flat_tracking_env_cfg(play=True), rl_cfg=load_rl_cfg(_G1_TRACK),
                      runner_cls=MotionTrackingOnPolicyRunner)
if "SuperMimic-GenCoord-RPO" not in list_tasks():
  register_mjlab_task(task_id="SuperMimic-GenCoord-RPO", env_cfg=rpo_gencoord_env_cfg(),
                      play_env_cfg=rpo_gencoord_env_cfg(play=True), rl_cfg=load_rl_cfg(_G1_TRACK))
