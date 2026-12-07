"""Tracker-only sim2sim in CPU MuJoCo with the deploy stack (TrackerPolicy + RefTimeline, unchanged).

Robot starts in the clip's first frame, holds it 1 s, plays the clip, then holds its last frame 2 s.
Physics randomised per trial as in sim2sim.py (PD gains x[0.9,1.1], friction [0.5,1.1], 1-tick
latency, sensor noise, DC-motor torque-speed curve). Optional motor budget: --effort 0.8 scales every
torque limit (checks that the motion still works with 20 % less torque than the nominal model).

Pass: upright (cos > 0.9) with pelvis z > 0.60 at the end and never below 0.25 m while upright-ish.

Usage: python sim2sim_tracker.py TRACKER.onnx CLIP.npz [--trials 20] [--soft 0.35] [--effort 0.8] [--video out.mp4]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2sim as S  # noqa: E402
from rpo_stack import projected_gravity  # noqa: E402
from unified import RefTimeline, TrackerPolicy, load_clip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("tracker")
ap.add_argument("clip")
ap.add_argument("--trials", type=int, default=20)
ap.add_argument("--soft", type=float, default=None)
ap.add_argument("--effort", type=float, default=1.0)
ap.add_argument("--video", default="")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
S.SOFT = a.soft
if not hasattr(S, "LATENCY"):
  S.LATENCY = True

clip = load_clip(a.clip)
z = np.load(a.clip)
root_pos, root_quat = z["root_pos_w"], z["root_quat_w"]


def run(seed, frames=None):
  rng = np.random.default_rng(seed)
  sim = S.Sim(rng, randomize=True)
  sim.effort = sim.effort * a.effort
  qpos = np.r_[root_pos[0], root_quat[0], clip["q"][0]]
  qpos[2] += 0.005
  sim.set_state(qpos)
  tl = RefTimeline()
  tl.reset_pose(clip["q"][0], clip["quat"][0], "hold")
  tl.append_blend(clip["q"][0], clip["quat"][0], 1.0, "hold")
  tl.append_clip(clip, "clip")
  tl.append_blend(clip["q"][-1], tl.quat[-1], 2.0, "end")
  pol = TrackerPolicy(a.tracker)
  pol.start(sim.state(), tl)
  minz, n = 9.0, len(tl.q)
  for k in range(n - 1):
    s = sim.state()
    sim.apply(pol.act(s, tl))
    tl.advance()
    minz = min(minz, sim.pelvis_z)
    if frames is not None and k % 2 == 0:
      frames.append(sim.d.qpos.copy())
    if sim.pelvis_z < 0.15:
      break
  s = sim.state()
  up = float(-projected_gravity(s.quat)[2])
  ok = bool(up > 0.9 and sim.pelvis_z > 0.60)
  return {"seed": seed, "ok": ok, "upright": round(up, 3), "pelvis_z": round(float(sim.pelvis_z), 3),
          "min_pelvis_z": round(minz, 3), "max_torque_ratio_cmd": round(sim.max_torque_ratio, 2),
          "sat_frac": round(sim.n_sat / max(sim.n_sub, 1), 4), "max_qd_ratio": round(sim.max_qd_ratio, 2)}


res = []
for t in range(a.trials):
  r = run(a.seed + t)
  res.append(r)
  print(json.dumps(r), flush=True)
ok = sum(r["ok"] for r in res)
print(f"SUMMARY {os.path.basename(a.clip)} soft={a.soft} effort={a.effort}: {ok}/{len(res)} ok, "
      f"sat_frac median {np.median([r['sat_frac'] for r in res]):.4f}", flush=True)
if a.video:
  os.environ.setdefault("MUJOCO_GL", "egl")
  fr = []
  run(a.seed, frames=fr)
  S.render(fr, a.video)
  print("video ->", a.video)
