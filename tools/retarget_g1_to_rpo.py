#!/usr/bin/env python3
"""Retarget 50 Hz G1 mjlab clips (BONES-SEED / LAFAN converted) to RoboParty RPO (23 DoF).

Per frame damped-least-squares IK on the RPO model (rpolab/assets/rpo_sm.xml):
  * init / regularizer: each RPO joint copies its G1 counterpart (JMAP), with the sign set by
    the joint axes at zero pose (RPO's hip yaw/roll axes are tilted 30 deg), clipped to RPO limits;
  * targets: world orientation of pelvis / torso / thighs / shins / feet / upper arms / forearms,
    world position of pelvis, feet and hands after scaling the whole G1 motion uniformly by S
    (hip-to-ankle length ratio RPO/G1). Every link frame of both robots is world-aligned at
    zero pose, so orientations are compared directly.
  * RPO lacks waist roll/pitch and the wrist: the torso orientation is matched as far as the hips
    allow, hands by position only.
Ground: RPO's lowest collision point is matched to S * max(G1 lowest point, 0) per frame
(smoothed), then any residual penetration > TOL is lifted, like fix_and_pack.py.
Output clips have the same fields as convert_bones.py, with RPO joint order.

Usage: python -I retarget_g1_to_r1.py --clips G1/clips --list keep.csv --out DIR [--workers N]
"""
from __future__ import annotations

import argparse
import csv
import functools
import multiprocessing as mp
import os

import mujoco
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
R1_XML = os.path.join(HERE, "..", "rpolab", "assets", "rpo_sm.xml")
FPS = 50.0
S = 0.841         # RPO / G1 hip-to-ankle length (0.550 / 0.654)
TOL = 0.005       # allowed penetration (m)

# (g1 body, r1 body, rot weight, pos weight)
TARGETS = [
  ("pelvis", "base_link", 1.0, 2.0),
  ("torso_link", "torso_link", 1.0, 0.0),
  ("left_hip_yaw_link", "left_thigh_pitch_link", 0.4, 0.0),
  ("right_hip_yaw_link", "right_thigh_pitch_link", 0.4, 0.0),
  ("left_knee_link", "left_knee_link", 0.4, 0.0),
  ("right_knee_link", "right_knee_link", 0.4, 0.0),
  ("left_ankle_roll_link", "left_ankle_roll_link", 0.8, 4.0),
  ("right_ankle_roll_link", "right_ankle_roll_link", 0.8, 4.0),
  ("left_shoulder_yaw_link", "left_arm_yaw_link", 0.3, 0.0),
  ("right_shoulder_yaw_link", "right_arm_yaw_link", 0.3, 0.0),
  ("left_elbow_link", "left_elbow_yaw_link", 0.3, 0.0),
  ("right_elbow_link", "right_elbow_yaw_link", 0.3, 0.0),
  ("left_wrist_yaw_link", "left_hand_link", 0.0, 1.5),
  ("right_wrist_yaw_link", "right_hand_link", 0.0, 1.5),
]
# RPO joint -> G1 joint used for the initial guess / regularizer (sign from the zero-pose axes)
JMAP = {}
for _s in ("left", "right"):
  JMAP.update({f"{_s}_thigh_yaw_joint": f"{_s}_hip_yaw_joint", f"{_s}_thigh_roll_joint": f"{_s}_hip_roll_joint",
               f"{_s}_thigh_pitch_joint": f"{_s}_hip_pitch_joint", f"{_s}_knee_joint": f"{_s}_knee_joint",
               f"{_s}_ankle_pitch_joint": f"{_s}_ankle_pitch_joint", f"{_s}_ankle_roll_joint": f"{_s}_ankle_roll_joint",
               f"{_s}_arm_pitch_joint": f"{_s}_shoulder_pitch_joint", f"{_s}_arm_roll_joint": f"{_s}_shoulder_roll_joint",
               f"{_s}_arm_yaw_joint": f"{_s}_shoulder_yaw_joint", f"{_s}_elbow_pitch_joint": f"{_s}_elbow_joint",
               f"{_s}_elbow_yaw_joint": f"{_s}_wrist_roll_joint"})
JMAP["torso_joint"] = "waist_yaw_joint"
REG = 0.05        # pull toward copied joint angles
MU = 1e-3         # LM damping


class Ground:
  """Exact lowest point of all collision geoms (sphere/capsule/box/mesh)."""

  def __init__(self, m):
    self.m = m
    self.coll = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    self.mesh_v = {}
    for g in self.coll:
      if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        self.mesh_v[g] = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].copy()

  def lowest(self, d):
    m, best = self.m, np.inf
    for g in self.coll:
      t = m.geom_type[g]
      R = d.geom_xmat[g].reshape(3, 3)
      z = d.geom_xpos[g, 2]
      sz = m.geom_size[g]
      if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        low = z - sz[0]
      elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        low = z - abs(R[2, 2]) * sz[1] - sz[0]
      elif t == mujoco.mjtGeom.mjGEOM_BOX:
        low = z - np.abs(R[2]) @ sz
      elif t == mujoco.mjtGeom.mjGEOM_MESH:
        low = z + (self.mesh_v[g] @ R[2]).min()
      else:
        continue
      best = min(best, low)
    return best


@functools.cache
def models():
  # load the G1 MJCF straight from the mjlab package files: importing mjlab pulls in torch
  # (~1.5 GB per worker), which with 100+ workers exhausted the shared server's memory
  import importlib.util
  root = importlib.util.find_spec("mjlab").submodule_search_locations[0]
  g = mujoco.MjModel.from_xml_path(os.path.join(root, "asset_zoo", "robots", "unitree_g1", "xmls", "g1.xml"))
  r = mujoco.MjModel.from_xml_path(R1_XML)
  gj = [g.joint(i).name for i in range(g.njnt) if g.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
  rj = [r.joint(i).name for i in range(r.njnt) if r.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
  copy_idx = np.array([gj.index(JMAP[n]) for n in rj])
  # sign: +1 when the RPO joint axis points like its G1 counterpart at zero pose
  dg0, dr0 = mujoco.MjData(g), mujoco.MjData(r)
  mujoco.mj_kinematics(g, dg0)
  mujoco.mj_kinematics(r, dr0)
  copy_sign = np.array([np.sign(dr0.xaxis[r.joint(n).id] @ dg0.xaxis[g.joint(JMAP[n]).id]) or 1.0 for n in rj])
  lo = r.jnt_range[1:, 0].copy()
  hi = r.jnt_range[1:, 1].copy()
  tg = [(g.body(a).id, r.body(b).id, wr, wp) for a, b, wr, wp in TARGETS]
  # G1 collision geoms are capsules / spheres only
  return g, r, rj, (copy_idx, copy_sign), lo, hi, tg, Ground(g), Ground(r)


@functools.cache
def _jreg(nv):
  J = np.zeros((nv - 6, nv))
  J[:, 6:] = np.eye(nv - 6) * REG
  return J


@functools.cache
def _eye(nv):
  return np.eye(nv)


_Q = np.empty(4)
_V = np.empty(3)


def rot_err(Rt, Rc):
  """World-frame rotation vector of Rt @ Rc.T (MuJoCo C routines; scipy is 50x slower)."""
  mujoco.mju_mat2Quat(_Q, (Rt @ Rc.T).ravel())
  if _Q[0] < 0:
    _Q[:] = -_Q
  mujoco.mju_quat2Vel(_V, _Q, 1.0)
  return _V.copy()


def solve_frame(r, d, q, q_copy, goals, tg, lo, hi, iters):
  nv = r.nv
  jacp = np.zeros((3, nv))
  jacr = np.zeros((3, nv))
  for _ in range(iters):
    d.qpos[:] = q
    mujoco.mj_kinematics(r, d)
    mujoco.mj_comPos(r, d)
    rows, errs = [], []
    for (gb, rb, wr, wp), (pt, Rt) in zip(tg, goals):
      mujoco.mj_jacBody(r, d, jacp, jacr, rb)
      if wp > 0:
        rows.append(wp * jacp)
        errs.append(wp * (pt - d.xpos[rb]))
      if wr > 0:
        Rc = d.xmat[rb].reshape(3, 3)
        e = rot_err(Rt, Rc)
        rows.append(wr * jacr)
        errs.append(wr * e)
    rows.append(_jreg(nv))
    errs.append(REG * (q_copy - q[7:]))
    J = np.vstack(rows)
    e = np.concatenate(errs)
    dq = np.linalg.solve(J.T @ J + MU * _eye(nv), J.T @ e)
    mujoco.mj_integratePos(r, q, dq, 1.0)
    q[7:] = np.clip(q[7:], lo, hi)
    if np.abs(dq).max() < 1e-4:
      break
  return q


def velocities(pos, quat_wxyz, jp):
  dt = 1.0 / FPS
  rot = Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]])
  lin = np.gradient(pos, dt, axis=0)
  jv = np.gradient(jp, dt, axis=0)
  rv = (rot[1:] * rot[:-1].inv()).as_rotvec() / dt
  ang = np.zeros_like(pos)
  ang[0], ang[-1] = rv[0], rv[-1]
  ang[1:-1] = 0.5 * (rv[:-1] + rv[1:])
  return lin, ang, jv


def retarget_one(rel, clips, out):
  try:
    g, r, rj, copy_idx, lo, hi, tg, ground_g, ground_r = models()
    dg, dr = mujoco.MjData(g), mujoco.MjData(r)
    with np.load(os.path.join(clips, rel[:-4] + ".npz")) as z:
      gpos, gquat, gjp = z["root_pos_w"].astype(np.float64), z["root_quat_w"].astype(np.float64), z["joint_pos"].astype(np.float64)
    T = len(gpos)
    Q = np.zeros((T, r.nq))
    g_low = np.zeros(T)
    perr = {"foot": [], "hand": []}
    rerr = []
    q = None
    for k in range(T):
      dg.qpos[:3], dg.qpos[3:7], dg.qpos[7:] = gpos[k], gquat[k], gjp[k]
      mujoco.mj_kinematics(g, dg)
      g_low[k] = ground_g.lowest(dg)
      goals = [(S * dg.xpos[gb], dg.xmat[gb].reshape(3, 3).copy()) for gb, _, _, _ in tg]
      q_copy = np.clip(copy_idx[1] * gjp[k, copy_idx[0]], lo, hi)
      if q is None:
        q = np.r_[S * gpos[k], gquat[k], q_copy]
        iters = 40
      else:
        iters = 6
      q = solve_frame(r, dr, q, q_copy, goals, tg, lo, hi, iters)
      Q[k] = q
      dr.qpos[:] = q
      mujoco.mj_kinematics(r, dr)
      for i, ((gb, rb, _, _), (pt, Rt)) in enumerate(zip(tg, goals)):
        if "ankle" in TARGETS[i][1]:
          perr["foot"].append(np.linalg.norm(pt - dr.xpos[rb]))
        elif "hand" in TARGETS[i][1]:
          perr["hand"].append(np.linalg.norm(pt - dr.xpos[rb]))
        elif TARGETS[i][1] == "torso_link":
          rerr.append(np.degrees(np.linalg.norm(rot_err(Rt, dr.xmat[rb].reshape(3, 3)))))
    # ground matching
    r_low = np.zeros(T)
    for k in range(T):
      dr.qpos[:] = Q[k]
      mujoco.mj_kinematics(r, dr)
      r_low[k] = ground_r.lowest(dr)
    target = S * np.maximum(g_low, 0.0)
    shift = gaussian_filter1d(r_low - target, sigma=2, mode="nearest")
    low2 = r_low - shift
    raw = np.maximum(0.0, -(low2 + TOL))
    lift = gaussian_filter1d(maximum_filter1d(raw, size=21, mode="nearest"), sigma=3, mode="nearest")
    lift = np.maximum(lift, raw)
    Q[:, 2] += -shift + lift
    pos, quat, jp = Q[:, :3], Q[:, 3:7].copy(), Q[:, 7:]
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    for k in range(1, T):
      if np.dot(quat[k], quat[k - 1]) < 0:
        quat[k] = -quat[k]
    lin, ang, jv = velocities(pos, quat, jp)
    vlim = r.actuator_ctrlrange[:, 1] if r.nu else None
    dst = os.path.join(out, "clips", rel[:-4] + ".npz")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez(dst, root_pos_w=pos.astype(np.float32), root_quat_w=quat.astype(np.float32),
             root_lin_vel_w=lin.astype(np.float32), root_ang_vel_w=ang.astype(np.float32),
             joint_pos=jp.astype(np.float32), joint_vel=jv.astype(np.float32),
             joint_names=np.array(rj), fps=np.array(FPS))
    at_lim = np.mean((jp <= lo + 1e-3) | (jp >= hi - 1e-3))
    fe, he = np.array(perr["foot"]), np.array(perr["hand"])
    st = dict(rel=rel, frames=T,
              foot_err_mean=float(fe.mean()), foot_err_p99=float(np.percentile(fe, 99)),
              hand_err_mean=float(he.mean()), hand_err_p99=float(np.percentile(he, 99)),
              torso_rot_err_mean=float(np.mean(rerr)), torso_rot_err_p99=float(np.percentile(rerr, 99)),
              low_after_min=float((low2 + lift).min()), lift_max=float(lift.max()),
              shift_absmax=float(np.abs(shift).max()), at_limit_frac=float(at_lim),
              max_jvel=float(np.abs(jv).max()),
              max_jvel_leg=float(np.abs(jv[:, :13]).max()), max_jvel_arm=float(np.abs(jv[:, 13:]).max()),
              max_jvel_ankle=float(np.abs(jv[:, [4, 5, 10, 11]]).max()),
              max_jvel_name=rj[int(np.abs(jv).max(0).argmax())])
    return st, None
  except Exception as e:  # noqa: BLE001
    return {"rel": rel}, f"{type(e).__name__}: {e}"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--clips", required=True)
  ap.add_argument("--list", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--workers", type=int, default=64)
  ap.add_argument("--limit", type=int, default=0)
  a = ap.parse_args()
  rels = pd.read_csv(a.list)["rel"].tolist()
  if a.limit:
    rels = rels[: a.limit]
  os.makedirs(a.out, exist_ok=True)
  fn = functools.partial(retarget_one, clips=a.clips, out=a.out)
  ok = bad = 0
  w = None
  with open(os.path.join(a.out, "stats.csv"), "w", newline="") as fs, \
       open(os.path.join(a.out, "errors.txt"), "w") as fe, \
       mp.get_context("spawn").Pool(a.workers) as pool:
    for i, (st, err) in enumerate(pool.imap_unordered(fn, rels, chunksize=8)):
      if err:
        bad += 1
        fe.write(f"{st['rel']}\t{err}\n")
        fe.flush()
      else:
        ok += 1
        if w is None:
          w = csv.DictWriter(fs, fieldnames=list(st.keys()))
          w.writeheader()
        w.writerow(st)
      if (i + 1) % 1000 == 0:
        print(f"{i+1}/{len(rels)} ok={ok} bad={bad}", flush=True)
  print(f"done ok={ok} bad={bad}", flush=True)


if __name__ == "__main__":
  main()
