"""Wrap each backflip clip in the exact transitions the deploy stack plays, so the flip policy is trained on them:

  [deploy stand pose, HOLD_IN s] -> [blend to the flip's first frame, BLEND s] -> [flip]
    -> [blend to the deploy stand pose, BLEND s] -> [stand, HOLD_OUT s]

The stand pose is the last frame of the LAFAN prone get-up (the tracker's standing pose in deploy). Joint angles
blend linearly, the pelvis orientation by slerp (heading kept from the flip clip), the pelvis position linearly;
velocities by finite differences. The result goes through fix_and_pack.py like any clip.

Usage: python flip_transitions.py FLIP_DIR STAND_CLIP.npz OUT_DIR [--blend 1.5] [--hold-in 1.0] [--hold-out 2.0]
Writes OUT_DIR/clips/flipx/<name>.npz and OUT_DIR/keep.csv.
"""
import argparse
import csv
import glob
import os

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

ap = argparse.ArgumentParser()
ap.add_argument("flips"); ap.add_argument("stand"); ap.add_argument("out")
ap.add_argument("--blend", type=float, default=1.5)
ap.add_argument("--hold-in", type=float, default=1.0)
ap.add_argument("--hold-out", type=float, default=2.0)
a = ap.parse_args()
FPS = 50.0
st = np.load(a.stand)
stand_q, stand_z = st["joint_pos"][-1].astype(np.float64), float(st["root_pos_w"][-1, 2])
stand_quat = st["root_quat_w"][-1].astype(np.float64)


def yaw(qwxyz):
  return R.from_quat(qwxyz[[1, 2, 3, 0]]).as_euler("ZYX")[0]


def upright_with_yaw(qwxyz_stand, yaw_rad):
  r = R.from_quat(qwxyz_stand[[1, 2, 3, 0]])
  e = r.as_euler("ZYX"); e[0] = yaw_rad
  return R.from_euler("ZYX", e).as_quat()[[3, 0, 1, 2]]


def segment(q0, q1, p0, p1, r0, r1, n):
  u = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
  s = 0.5 - 0.5 * np.cos(np.pi * u)  # smooth start/stop
  q = q0 + s * (q1 - q0)
  p = p0 + s * (p1 - p0)
  sl = Slerp([0, 1], R.from_quat(np.stack([r0[[1, 2, 3, 0]], r1[[1, 2, 3, 0]]])))
  quat = sl(s[:, 0]).as_quat()[:, [3, 0, 1, 2]]
  return q, p, quat


out_clips = os.path.join(a.out, "clips", "flipx")
os.makedirs(out_clips, exist_ok=True)
keep = []
for f in sorted(glob.glob(os.path.join(a.flips, "flip_360_*.npz"))):
  z = np.load(f)
  fq, fp, fr = z["joint_pos"].astype(np.float64), z["root_pos_w"].astype(np.float64), z["root_quat_w"].astype(np.float64)
  y0, y1 = yaw(fr[0]), yaw(fr[-1])
  s_in = upright_with_yaw(stand_quat, y0)
  s_out = upright_with_yaw(stand_quat, y1)
  p_in = np.array([fp[0, 0], fp[0, 1], stand_z]); p_out = np.array([fp[-1, 0], fp[-1, 1], stand_z])
  nh_in, nb, nh_out = int(a.hold_in * FPS), int(a.blend * FPS), int(a.hold_out * FPS)
  hq, hp, hr = np.repeat(stand_q[None], nh_in, 0), np.repeat(p_in[None], nh_in, 0), np.repeat(s_in[None], nh_in, 0)
  bq, bp, br = segment(stand_q, fq[0], p_in, fp[0], s_in, fr[0], nb)
  cq, cp, cr = segment(fq[-1], stand_q, fp[-1], p_out, fr[-1], s_out, nb)
  eq, ep, er = np.repeat(stand_q[None], nh_out, 0), np.repeat(p_out[None], nh_out, 0), np.repeat(s_out[None], nh_out, 0)
  q = np.concatenate([hq, bq, fq, cq, eq]); p = np.concatenate([hp, bp, fp, cp, ep]); r = np.concatenate([hr, br, fr, cr, er])
  for k in range(1, len(r)):  # quaternion hemisphere continuity
    if np.dot(r[k], r[k - 1]) < 0:
      r[k] = -r[k]
  qd = np.gradient(q, 1 / FPS, axis=0)
  lv = np.gradient(p, 1 / FPS, axis=0)
  rot = R.from_quat(r[:, [1, 2, 3, 0]])
  dr = rot[1:] * rot[:-1].inv()
  av = np.vstack([dr.as_rotvec() * FPS, (dr.as_rotvec() * FPS)[-1:]])
  name = os.path.basename(f)[:-4] + "_x"
  np.savez(os.path.join(out_clips, name + ".npz"), fps=np.array(FPS), joint_names=z["joint_names"],
           joint_pos=q.astype(np.float32), joint_vel=qd.astype(np.float32), root_pos_w=p.astype(np.float32),
           root_quat_w=r.astype(np.float32), root_lin_vel_w=lv.astype(np.float32), root_ang_vel_w=av.astype(np.float32))
  keep.append(f"flipx/{name}.csv")
  print(f"{name}: {len(fq) / FPS:.1f}s flip -> {len(q) / FPS:.1f}s with transitions")
with open(os.path.join(a.out, "keep.csv"), "w", newline="") as fh:
  w = csv.writer(fh); w.writerow(["rel"]); [w.writerow([k]) for k in keep]
print(len(keep), "clips ->", a.out)
