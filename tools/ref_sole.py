"""Sole tilt / height of the reference stand pose (FK) and of a few frames of a clip.
usage: ref_sole.py CLIP.npz [frames...]"""
import os, sys
import mujoco, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deploy_rpo"))
import sim2sim as S
from unified import load_clip
m, _, _ = S.build_model()
d = mujoco.MjData(m)
c = load_clip(sys.argv[1]); fr = [int(x) for x in sys.argv[2:]] or [len(c["q"]) - 1]
for f in fr:
  d.qpos[:3] = c["pos"][f] if "pos" in c else [0, 0, 0.75]; d.qpos[3:7] = c["quat"][f]; d.qpos[7:] = c["q"][f]
  mujoco.mj_forward(m, d)
  out = []
  for b in ("left_ankle_roll_link", "right_ankle_roll_link"):
    R = d.xmat[m.body(b).id].reshape(3, 3)
    out.append(f"{b[:5]} tilt {np.degrees(np.arccos(min(1, abs(R[2, 2])))):5.1f} deg (roll-ish {np.degrees(np.arctan2(R[2,1], R[2,2])):+5.1f}, pitch-ish {np.degrees(np.arcsin(-np.clip(R[2,0],-1,1))):+5.1f})")
  print(f"frame {f}: " + " | ".join(out))
