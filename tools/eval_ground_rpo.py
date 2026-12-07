"""Success rate of an RPO tracker on a clip list under several ground softness levels.

u = 0 hard floor, u = 0.5 gym mat, u = 1 thick foam mat (same parametrisation as rpolab.robust:
solref 0.02 -> 0.20 s, solimp dmin 0.9 -> 0.5, width 1 -> 40 mm). Each env plays one clip from
frame 0 to its end with sensor noise; a fall = anchor_pos/anchor_ori termination before the end.

Usage: python eval_ground_rpo.py RUN_DIR CLIPS.txt --u 0 0.5 1 [--task T] [--envs 512] [--out res.json]
"""
import argparse
import json
import os

import mjlab.tasks  # noqa: F401
import rpolab.tasks  # noqa: F401
import rpolab.robust as rb
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs.mdp.dr._core import _get_entity_indices

import supermimic.tasks  # noqa: F401
from supermimic.representations import PROPRIO_NOISE_HALF_WIDTHS
from supermimic.runners.exporter import _SingleEncoderOnnx
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("clips")
ap.add_argument("--u", type=float, nargs="+", default=[0.0, 0.5, 1.0])
ap.add_argument("--task", default="SuperMimic-GenCoord-RPO")
ap.add_argument("--envs", type=int, default=512)
ap.add_argument("--history", type=int, default=10)
ap.add_argument("--out", default="")
ap.add_argument("--torque", action="store_true")
a = ap.parse_args()
dev = "cuda:0"
files = [l.strip() for l in open(a.clips) if l.strip()]

cfg = load_env_cfg(a.task, play=True)
cfg.scene.num_envs = a.envs
cfg.commands["motion"].motion_file = files
cfg.commands["motion"].sampling_mode = "start"
cfg.observations["actor"].enable_corruption = False
# registers per-env solref/solimp so they can be overwritten below
cfg.events["contact_softness"] = EventTermCfg(mode="startup", func=rb.contact_softness, params={"hard_prob": 1.0})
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
asset = U.scene["robot"]
gids = _get_entity_indices(asset.indexing, rb._ALL_GEOMS, "geom", False).long()
m = U.sim.model
N, H = a.envs, a.history
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = json.load(open(os.path.join(W, "deploy_rpo", "rpo_joint_params.json")))
jn = list(asset.joint_names)
eff = torch.tensor([P["effort"][P["joint_names"].index(n)] for n in jn], device=dev)
vlim = torch.tensor([P["vel_limit"][P["joint_names"].index(n)] for n in jn], device=dev)
maxlen = int((ends - torch.cat([ends.new_zeros(1), ends[:-1]])).max().item()) + 5


def set_softness(u):
  m.geom_solref[:, gids, 0] = 0.02 + 0.18 * u
  m.geom_solimp[:, gids, 0] = max(0.3, 0.9 - 0.4 * u)
  m.geom_solimp[:, gids, 2] = 0.001 + 0.039 * u


results = {}
for u in a.u:
  set_softness(u)
  env.reset()
  clip = torch.searchsorted(ends, cmd.time_steps, right=True).clamp(max=len(ends) - 1)
  done = torch.zeros(N, dtype=torch.bool, device=dev)
  failed = torch.zeros_like(done)
  hist = None
  pk_t = torch.zeros(N, len(jn), device=dev); pk_v = torch.zeros_like(pk_t); sat = torch.zeros_like(pk_t); nst = torch.zeros(N, device=dev)
  for step in range(maxlen):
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
    if a.torque:
      live = (~done).float()[:, None]
      rt = asset.data.qfrc_actuator.abs() / eff; rv = asset.data.joint_vel.abs() / vlim
      pk_t = torch.maximum(pk_t, rt * live); pk_v = torch.maximum(pk_v, rv * live)
      sat += (rt > 0.95).float() * live; nst += live[:, 0]
    tf = torch.zeros_like(done)
    for nm in ("anchor_pos", "anchor_ori"):
      if nm in tm.active_terms:
        tf |= tm.get_term(nm).bool()
    newly = dones.bool() & ~done
    failed |= newly & tf
    done |= newly
    if bool(done.all()):
      break
    if newly.any():
      hist[newly] = o[newly][:, None].repeat(1, H, 1)
  per = {}
  for e in range(N):
    nm = cmd.motion.motion_names[int(clip[e])]
    d = per.setdefault(nm, [0, 0]); d[0] += int(not failed[e]); d[1] += 1
  sr = float((~failed).float().mean())
  results[str(u)] = {"success_rate": sr, "episodes": N, "per_clip": per}
  print(f"u={u}: success {sr:.3f} ({int((~failed).sum())}/{N})", flush=True)
  if a.torque:
    ok = ~failed
    print("   joint                         peak|tau|/effort(med,max)  peak|qd|/vlim(med,max)  time>95%effort", flush=True)
    for j, n in enumerate(jn):
      print(f"   {n:30s} {pk_t[ok, j].median():.2f} {pk_t[ok, j].max():.2f}        {pk_v[ok, j].median():.2f} {pk_v[ok, j].max():.2f}        {float(sat[ok, j].sum() / nst[ok].sum()) * 100:5.2f}%", flush=True)
  for nm, (ok, t) in sorted(per.items()):
    print(f"   {nm:40s} {ok}/{t}", flush=True)
if a.out:
  json.dump(results, open(a.out, "w"), indent=1)
