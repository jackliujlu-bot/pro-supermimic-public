"""Per-joint torque saturation while a tracker policy holds the stand pose (and optionally plays a clip) in the deploy sim.
usage: sat_probe.py TRACKER.onnx [CLIP.npz]"""
import os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deploy_rpo"); sys.path.insert(0, D)
import sim2sim as S
from rpo_stack import NJ
from unified import RefTimeline, TrackerPolicy, load_clip
sys.argv += [""] * 2
stand = load_clip(os.path.join(D, "motions", "lafan_prone.npz"))
q0, quat0 = stand["q"][-1], stand["quat"][-1]
sat = np.zeros(NJ); sat_hi = np.zeros(NJ); n = [0]
orig = S.Sim.clip_torque
def clip(self, tau, qd):
  tc = orig(self, tau, qd)
  d = np.abs(tc - tau) > 1e-6
  sat[:] += d; sat_hi[:] += d & (np.abs(tau) < self.effort)  # clipped by the speed curve below the static limit
  n[0] += 1
  return tc
S.Sim.clip_torque = clip
sim = S.Sim(np.random.default_rng(0))
qp = np.zeros(sim.m.nq); qp[2] = 0.76; qp[3:7] = quat0; qp[7:] = q0
sim.set_state(qp)
tl = RefTimeline(); tl.reset_pose(q0.astype(float), quat0.astype(float), "stand")
p = TrackerPolicy(sys.argv[1]); p.start(sim.state(), tl)
for k in range(200):
  sim.apply(p.act(sim.state(), tl)); tl.advance()
print("stand 4 s: pelvis z", round(float(sim.pelvis_z), 3))
names = [sim.m.joint(j + 1).name for j in range(NJ)]
for j in np.argsort(-sat)[:6]:
  print(f"  {names[j]:26s} sat {sat[j]/n[0]:.3f} (by speed curve below static limit {sat_hi[j]/n[0]:.3f})")
tgt = sim.pending if sim.pending is not None else p.act(sim.state(), tl)
for nm in ("left_ankle_roll_joint", "right_ankle_roll_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint"):
  j = names.index(nm); jid = sim.m.joint(nm).id
  print(f"  {nm:24s} q {sim.d.qpos[7+j]:+.3f} target {tgt[j]:+.3f} stand_ref {q0[j]:+.3f} range {sim.m.jnt_range[jid].round(3)} "
        f"limited {sim.m.jnt_limited[jid]} actuator_frc {sim.d.qfrc_actuator[6+j]:+.1f} constraint_frc {sim.d.qfrc_constraint[6+j]:+.1f}")
print("joint            q      ref    target")
for j in range(13):
  print(f"  {names[j]:24s} {sim.d.qpos[7+j]:+.3f} {q0[j]:+.3f} {tgt[j]:+.3f}")
for b in ("left_ankle_roll_link", "right_ankle_roll_link"):
  try:
    R = sim.d.xmat[sim.m.body(b).id].reshape(3, 3)
    print(b, "sole tilt deg", round(float(np.degrees(np.arccos(abs(R[2, 2])))), 1), "z", round(float(sim.d.xpos[sim.m.body(b).id][2]), 3))
  except Exception as e:
    print(b, e)
print("bodies:", [sim.m.body(i).name for i in range(sim.m.nbody)][:16])
import mujoco
print("contacts:")
for i in range(sim.d.ncon):
  c = sim.d.contact[i]
  f = np.zeros(6); mujoco.mj_contactForce(sim.m, sim.d, i, f)
  g1, g2 = c.geom1, c.geom2
  n1 = sim.m.geom(g1).name or f"g{g1}"; n2 = sim.m.geom(g2).name or f"g{g2}"
  b1 = sim.m.body(sim.m.geom_bodyid[g1]).name; b2 = sim.m.body(sim.m.geom_bodyid[g2]).name
  print(f"  {n1}({b1}) - {n2}({b2})  fn {f[0]:7.1f}  pos {np.round(c.pos, 3)}")
