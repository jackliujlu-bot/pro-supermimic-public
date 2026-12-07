"""RPO backflip acceptance exactly as deployed (port of the G1 script) (sim2sim, sensor noise + 20 ms latency, DC motors):

  dance tracker holds the standing pose 2 s -> switch to the flip policy, which plays the transition clip
  [stand -> blend -> backflip -> blend -> stand] -> switch back to the dance tracker at the standing pose, hold 2 s.

FLIP = pelvis rotated past -300 deg AND upright (>0.95, pelvis > 0.60 m (RPO stands at ~0.74 m)) for the whole last 1 s (under the dance tracker).

Usage: python flip_deploy_eval.py DANCE.onnx FLIP.onnx CLIPX.npz [CLIPX ...] [--trials 3] [--soft U] [--terrain H]
       [--seed-base 5000]   (CLIPX = transition clips from tools/flip_transitions.py)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2sim as S  # noqa: E402
from rpo_stack import projected_gravity  # noqa: E402
import mujoco  # noqa: E402
from unified import RefTimeline, TrackerPolicy, load_clip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("v10"); ap.add_argument("flip"); ap.add_argument("clips", nargs="+")
ap.add_argument("--trials", type=int, default=3)
ap.add_argument("--soft", type=float, default=None)
ap.add_argument("--terrain", type=float, default=None)
ap.add_argument("--seed-base", type=int, default=5000)
ap.add_argument("--frames", default="", help="save qpos every 40 ms of each trial to DIR/<clip>_<seed>.npy (for render_frames.py)")
a = ap.parse_args()


def lift_out_of_floor(sim):
  """Raise the base so the lowest collision geom sits 5 mm above the floor."""
  mujoco.mj_forward(sim.m, sim.d)
  low = np.inf
  for g in range(sim.m.ngeom):
    if sim.m.geom_bodyid[g] == 0 or not (sim.m.geom_contype[g] or sim.m.geom_conaffinity[g]):
      continue
    r = sim.m.geom_size[g, 0]
    if sim.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
      az = abs(sim.d.geom_xmat[g].reshape(3, 3)[2, 2])
      low = min(low, sim.d.geom_xpos[g, 2] - az * sim.m.geom_size[g, 1] - r)
    else:
      low = min(low, sim.d.geom_xpos[g, 2] - r)
  sim.d.qpos[2] += 0.005 - low
  mujoco.mj_forward(sim.m, sim.d)


S.SOFT, S.TERRAIN = a.soft, a.terrain
HERE = os.path.dirname(os.path.abspath(__file__))
stand = load_clip(os.path.join(HERE, "motions", "lafan_prone.npz"))
stand_q, stand_quat = stand["q"][-1], stand["quat"][-1]
ok = tot = 0
for c in a.clips:
  clip = load_clip(c)
  for t in range(a.trials):
    seed = a.seed_base + t
    rng = np.random.default_rng(seed)
    S.TERRAIN_SEED = seed
    sim = S.Sim(rng)
    qp = np.zeros(sim.m.nq); qp[2] = 0.75; qp[3:7] = stand_quat; qp[7:] = stand_q
    qp[:2] = rng.uniform(-1, 1, 2)
    sim.set_state(qp)
    lift_out_of_floor(sim)
    s = sim.state()
    tl = RefTimeline(); tl.reset_pose(stand_q.astype(float), stand_quat.astype(float), "stand")
    v10 = TrackerPolicy(a.v10); v10.start(s, tl)
    fr = []
    for k in range(100):  # v10 stands 2 s
      sim.apply(v10.act(sim.state(), tl)); tl.advance()
      if k % 2 == 0: fr.append(sim.d.qpos.copy())
    s = sim.state()
    tl.truncate(); tl.append_clip(clip, label="flip")  # deploy: the transition clip starts at the stand pose
    fp = TrackerPolicy(a.flip); fp.start(s, tl, last_action=v10.last_action)
    pitch, forces, qdr = 0.0, [], []
    vlim = S.VLIM
    while not tl.at_end:
      sim.apply(fp.act(sim.state(), tl)); tl.advance()
      if tl.t % 2 == 0: fr.append(sim.d.qpos.copy())
      pitch += np.degrees(sim.d.qvel[4]) * 0.02
      forces.append(sim.step_force)
      qdr.append(np.abs(sim.d.qvel[6:]) / vlim)
    f = np.convolve(forces, np.ones(2) / 2, mode="valid") if len(forces) > 1 else np.array(forces)
    land_bw = float(f.max()) / (sim.mass * 9.81)          # peak floor force, 40 ms average, x body weight
    qdr = np.array(qdr); over = float((qdr > 1.0).any(1).mean())  # fraction of flip steps with a joint above no-load speed
    v10.start(sim.state(), tl, last_action=fp.last_action)  # back to v10 at the stand pose
    up = []
    for k in range(100):
      s = sim.state()
      sim.apply(v10.act(s, tl)); tl.advance()
      if k % 2 == 0: fr.append(sim.d.qpos.copy())
      if k >= 50:
        up.append(-projected_gravity(s.quat)[2] > 0.95 and sim.pelvis_z > 0.60)
    flip = pitch < -300 and all(up)
    ok += flip; tot += 1
    if a.frames:
      os.makedirs(a.frames, exist_ok=True)
      np.save(os.path.join(a.frames, f"{os.path.basename(c)[:-4]}_{seed}.npy"), np.array(fr))
    hw = sim.hw_metrics()
    print(f"{os.path.basename(c)[:36]:36s} seed {seed}: {'FLIP' if flip else ('fell' if pitch < -300 else 'no-rot')} "
          f"rot {pitch:6.0f}  sat {hw['sat_frac']:.3f} land40ms {land_bw:.1f}bw qd_max {qdr.max():.2f} overspeed_steps {over:.3f}",
          flush=True)
print(f"DEPLOY FLIPS soft={a.soft} terrain={a.terrain}: {ok}/{tot}")
