"""Roll out an RPO SuperMimic tracker in mjlab (deploy-path actor, sensor noise on) and render
side-by-side videos: reference motion (left) vs simulated robot driven by the policy (right).

Usage: python render_tracker_rpo.py RUN_DIR OUT_DIR clip1.npz [clip2.npz ...] [--task T]
"""
import argparse
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import mjlab.tasks  # noqa: F401
import rpolab.tasks  # noqa: F401
import rpolab.robust  # noqa: F401
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from PIL import Image, ImageDraw

import supermimic.tasks  # noqa: F401
from supermimic.representations import PROPRIO_NOISE_HALF_WIDTHS
from supermimic.runners.exporter import _SingleEncoderOnnx
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("out_dir")
ap.add_argument("clips", nargs="+")
ap.add_argument("--task", default="SuperMimic-GenCoord-RPO")
ap.add_argument("--history", type=int, default=10)
ap.add_argument("--max-sec", type=float, default=20.0)
a = ap.parse_args()
dev = "cuda:0"
os.makedirs(a.out_dir, exist_ok=True)
N = len(a.clips)

cfg = load_env_cfg(a.task, play=True)
cfg.scene.num_envs = N
cfg.commands["motion"].motion_file = a.clips
cfg.commands["motion"].sampling_mode = "start"
cfg.observations["actor"].enable_corruption = False
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev))
rcfg = SuperMimicRunnerCfg(actor_obs="proprio", history_length=a.history)
wm = build_world_model(rcfg, env, dev)
actor = build_actor(rcfg, wm, dev)
actor.load_state_dict(torch.load(os.path.join(a.run_dir, "actor.pt"), map_location=dev))
actor.eval()
tw = wm.representation.proprio_term_widths(wm.num_actions)
pi = _SingleEncoderOnnx(actor, "motion", tw).to(dev).eval()
half = torch.cat([torch.full((w,), PROPRIO_NOISE_HALF_WIDTHS[n], device=dev)
                  for n, w in zip(PROPRIO_NOISE_HALF_WIDTHS, tw)])
U = env.unwrapped
om = U.observation_manager
goal_terms = om.active_terms["goal"]
gw = [om.group_obs_term_dim["goal"][i][0] for i in range(len(goal_terms))]
keep = torch.cat([torch.full((w,), n != "motion_anchor_pos_b", dtype=torch.bool)
                  for n, w in zip(goal_terms, gw)]).to(dev)
cmd = U.command_manager.get_term("motion")
ends = cmd.motion.motion_ends
tm = U.termination_manager
robot = U.scene["robot"]
origins = U.scene.env_origins
dt = U.step_dt

env.reset()
clip_idx = torch.searchsorted(ends, cmd.time_steps, right=True).clamp(max=len(ends) - 1)
names = [cmd.motion.motion_names[int(i)] for i in clip_idx]
lens = (ends - torch.cat([ends.new_zeros(1), ends[:-1]]))[clip_idx]
T = int(min(lens.max().item(), a.max_sec / dt)) + 2
H = a.history
hist = None
done = torch.zeros(N, dtype=torch.bool, device=dev)
fell = torch.zeros_like(done)
rec_r = [[] for _ in range(N)]   # robot qpos
rec_g = [[] for _ in range(N)]   # reference qpos
err_b = [[] for _ in range(N)]
nb = cmd.body_pos_w.shape[1]
for step in range(T):
  rq = torch.cat([robot.data.root_link_pos_w - origins, robot.data.root_link_quat_w, robot.data.joint_pos], -1)
  # reference: anchor-relative pose is not needed; use command body 0 (pelvis) pose + joint targets
  gq = torch.cat([cmd.body_pos_w[:, 0] - origins, cmd.body_quat_w[:, 0], cmd.joint_pos], -1)
  eb = torch.norm(cmd.body_pos_w - cmd.robot_body_pos_w, dim=-1).mean(-1)
  for e in range(N):
    if not done[e]:
      rec_r[e].append(rq[e].cpu().numpy()); rec_g[e].append(gq[e].cpu().numpy()); err_b[e].append(float(eb[e]))
  o = om.compute_group("actor")
  o = o + (torch.rand_like(o) * 2 - 1) * half
  hist = o[:, None].repeat(1, H, 1) if hist is None else torch.cat([hist[:, 1:], o[:, None]], 1)
  parts, i0 = [], 0
  for w in tw:
    parts.append(hist[:, :, i0:i0 + w].reshape(N, -1)); i0 += w
  g = om.compute_group("goal")[:, keep]
  with torch.no_grad():
    act = pi(torch.cat(parts + [g], -1))
  _, _, dones, _ = env.step(act)
  tf = torch.zeros_like(done)
  for nm in ("anchor_pos", "anchor_ori"):
    if nm in tm.active_terms:
      tf |= tm.get_term(nm).bool()
  newly = dones.bool() & ~done
  fell |= newly & tf
  done |= newly
  if bool(done.all()):
    break

# ---- render ----
xml = os.path.join(os.path.dirname(rpolab.tasks.__file__), "assets", "rpo_getup.xml")
m = mujoco.MjModel.from_xml_path(xml)
m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 960
jn = list(robot.joint_names)
adr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in jn])
d = mujoco.MjData(m)
W, Hh = 480, 540
ren = mujoco.Renderer(m, Hh, W)
opt = mujoco.MjvOption()
fps_out = 25
stride = max(1, round(1 / (dt * fps_out)))
summary = []
for e in range(N):
  frames = []
  R, G = np.array(rec_r[e]), np.array(rec_g[e])
  for k in range(0, len(R), stride):
    panel = []
    for q, lab in ((G[k], "reference"), (R[k], "policy (sim)")):
      d.qpos[:] = m.qpos0
      d.qpos[:3], d.qpos[3:7] = q[:3], q[3:7]
      d.qpos[adr] = q[7:]
      mujoco.mj_forward(m, d)
      cam = mujoco.MjvCamera(); cam.lookat = [q[0], q[1], 0.5]; cam.distance = 2.8
      cam.azimuth = 135; cam.elevation = -12
      ren.update_scene(d, cam, opt)
      im = Image.fromarray(ren.render())
      dr = ImageDraw.Draw(im); dr.text((8, 8), lab, fill=(255, 255, 0))
      panel.append(np.asarray(im))
    fr = np.concatenate(panel, 1)
    im = Image.fromarray(fr); dr = ImageDraw.Draw(im)
    dr.text((8, Hh - 20), f"{names[e]}  t={k*dt:5.2f}s  body err {err_b[e][k]*100:4.1f} cm", fill=(255, 255, 255))
    frames.append(np.asarray(im))
  out = os.path.join(a.out_dir, f"{e:02d}_{names[e]}.mp4")
  imageio.mimsave(out, frames, fps=fps_out, codec="libx264", quality=7, macro_block_size=8)
  s = {"clip": names[e], "sec": round(len(R) * dt, 2), "fell": bool(fell[e]), "body_err_cm": round(100 * float(np.mean(err_b[e])), 2)}
  summary.append(s); print(json.dumps(s), flush=True)
json.dump(summary, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1)
