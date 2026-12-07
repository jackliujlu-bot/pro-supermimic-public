#!/usr/bin/env python3
"""Build rpolab/assets/rpo_sm.xml from the official RoboParty rpo.xml (rpo_description, CERN-OHL-W).

Changes (kinematics, masses, inertias and joint ranges are untouched):
  * every link's mesh geom becomes visual only; collision is a fitted primitive named <body>_collision
    (box for pelvis / torso / feet, capsule otherwise). Mesh contacts are slow in MuJoCo Warp and the
    official model has one convex mesh per link. The shin capsule stops SHIN_CLEAR above the ankle joint
    (the fitted one overlapped the foot box).
  * a fixed head (box, HEAD_MASS kg nominal) on top of the torso: the user's RPO carries a fixed head
    of unknown mass (<= 5 kg); training randomizes its mass (rpolab.robot.HEAD_MASS_RANGE).
  * gyro / velocimeter / accelerometer at the pelvis IMU site (mjlab sensor names robot/imu_*)
  * no ground / lights / hfield (mjlab adds the terrain)

usage: python -I build_rpo_xml.py <rpo_description>/mjcf/rpo.xml <out.xml>
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
HEAD_MASS = 2.0
SHIN_CLEAR = 0.03  # m between the shin capsule surface and the ankle joint
BOX_BODIES = ("base_link", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link")

m = mujoco.MjModel.from_xml_path(str(src))
spec = mujoco.MjSpec.from_file(str(src))
spec.compiler.meshdir = str((out.parent / "meshes").resolve())
spec.modelname = "rpo"

# drop world clutter
for g in list(spec.worldbody.geoms):
  spec.delete(g)
for l in list(spec.worldbody.lights):
  spec.delete(l)
for h in list(spec.hfields):
  spec.delete(h)
for s in list(spec.sensors):  # joint / actuator sensors of the official file
  spec.delete(s)
for a in list(spec.actuators):  # mjlab adds its own PD actuators
  spec.delete(a)
for mat in list(spec.materials):
  if mat.name in ("matplane", "obstacle"):
    spec.delete(mat)
for t in list(spec.textures):
  spec.delete(t)


def mesh_vertices(gi):
  mid = m.geom_dataid[gi]
  v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
  R = np.zeros(9)
  mujoco.mju_quat2Mat(R, m.geom_quat[gi])
  return v @ R.reshape(3, 3).T + m.geom_pos[gi]


report = []
torso_top = None
for gi in range(m.ngeom):
  if m.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH:
    continue
  bname = m.body(m.geom_bodyid[gi]).name
  v = mesh_vertices(gi)
  body = spec.body(bname)
  # the source geom is unnamed: find it in the spec by mesh name
  sg = next(g for g in body.geoms if g.meshname == m.mesh(m.geom_dataid[gi]).name)
  sg.contype = 0
  sg.conaffinity = 0
  sg.group = 2
  sg.density = 0
  g = body.add_geom()
  g.name = bname.replace("_link", "") + "_collision"
  if bname in ("left_ankle_roll_link", "right_ankle_roll_link"):
    g.name = bname.split("_")[0] + "_foot_collision"
  g.group = 3
  g.rgba = [1, 0.4, 0.1, 0.5]
  g.density = 0
  g.contype = 1
  g.conaffinity = 1
  g.condim = 3
  g.friction = [0.9, 0.2, 0.2]
  if bname in BOX_BODIES:
    lo, hi = np.percentile(v, 1, axis=0), np.percentile(v, 99, axis=0)
    if "ankle" in bname:  # sole: use the full extent in z down to the lowest vertex
      lo[2] = v[:, 2].min()
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = (hi - lo) / 2
    g.pos = (hi + lo) / 2
    report.append((g.name, "BOX", np.round(g.size, 3), np.round(g.pos, 3)))
    if bname == "torso_link":
      torso_top = (v[:, 0].mean(), v[:, 1].mean(), v[:, 2].max(), lo, hi)
  else:
    c = v.mean(0)
    _, _, vt = np.linalg.svd(v - c, full_matrices=False)
    ax = vt[0]
    t = (v - c) @ ax
    radial = np.linalg.norm((v - c) - np.outer(t, ax), axis=1)
    r = float(np.percentile(radial, 85))
    lo, hi = np.percentile(t, 2), np.percentile(t, 98)
    half = max(0.0, (hi - lo) / 2 - r)
    mc = c + ax * (lo + hi) / 2
    if half < 1e-3:
      g.type = mujoco.mjtGeom.mjGEOM_SPHERE
      g.size = [r, 0, 0]
      g.pos = mc
    else:
      a, b = mc - ax * half, mc + ax * half
      if bname.endswith("_knee_link"):
        # the shin mesh includes the ankle linkage down to the ankle axis, so the fitted capsule reached
        # into the foot box (contact in every pose -> a false ankle-roll stop at ~0.36 rad). End the shin
        # capsule SHIN_CLEAR above the ankle joint so the foot only meets its real joint limits.
        aj = np.array(spec.body(bname.replace("knee", "ankle_pitch")).pos)
        lo_end, hi_end = (a, b) if np.linalg.norm(a - aj) < np.linalg.norm(b - aj) else (b, a)
        u = (hi_end - lo_end) / max(np.linalg.norm(hi_end - lo_end), 1e-9)
        need = r + SHIN_CLEAR - np.linalg.norm(lo_end - aj)
        if need > 0:
          lo_end = lo_end + u * need
        a, b = lo_end, hi_end
      g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
      g.fromto = np.r_[a, b]
      g.size = [r, 0, 0]
      half = np.linalg.norm(b - a) / 2
    report.append((g.name, "CAP", round(r, 3), round(2 * half, 3)))

# massless hand frames at the forearm tips (tracking / retarget end effectors)
for side in ("left", "right"):
  bname = f"{side}_elbow_yaw_link"
  gi = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(bname).id
            and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH)
  v = mesh_vertices(gi)
  d = np.linalg.norm(v, axis=1)  # distance from the elbow-yaw joint
  tip = v[d >= np.percentile(d, 95)].mean(0)
  hb = spec.body(bname).add_body()
  hb.name = f"{side}_hand_link"
  hb.pos = tip
  report.append((hb.name, "TIP", np.round(tip, 3), ""))

# fixed head on top of the torso
cx, cy, ztop, tlo, thi = torso_top
torso = spec.body("torso_link")
head = torso.add_body()
head.name = "head_link"
hs = np.array([0.085, 0.09, 0.09])  # half sizes (m): ~17 x 18 x 18 cm head shell
head.pos = [cx, 0.0, ztop + hs[2]]
hg = head.add_geom()
hg.name = "head_collision"
hg.type = mujoco.mjtGeom.mjGEOM_BOX
hg.size = hs
hg.group = 3
hg.mass = HEAD_MASS  # uniform box inertia
hg.contype = 1
hg.conaffinity = 1
hg.condim = 3
hg.rgba = [0.9, 0.9, 0.95, 1]
hv = head.add_geom()  # visual copy so renders show the head
hv.type = mujoco.mjtGeom.mjGEOM_BOX
hv.size = hs
hv.contype = 0
hv.conaffinity = 0
hv.group = 2
hv.density = 0
hv.rgba = [0.85, 0.85, 0.9, 1]

# IMU sensors at the pelvis IMU site
for kind, name in ((mujoco.mjtSensor.mjSENS_GYRO, "imu_ang_vel"),
                   (mujoco.mjtSensor.mjSENS_VELOCIMETER, "imu_lin_vel"),
                   (mujoco.mjtSensor.mjSENS_ACCELEROMETER, "imu_lin_acc")):
  s = spec.add_sensor()
  s.name = name
  s.type = kind
  s.objtype = mujoco.mjtObj.mjOBJ_SITE
  s.objname = "imu"
s = spec.add_sensor()
s.name = "root_angmom"
s.type = mujoco.mjtSensor.mjSENS_SUBTREEANGMOM
s.objtype = mujoco.mjtObj.mjOBJ_BODY
s.objname = "base_link"

spec.compile()
out.write_text(spec.to_xml())
mm = mujoco.MjModel.from_xml_path(str(out))
print("wrote", out, "mass", round(float(mm.body_subtreemass[1]), 3), "ngeom", mm.ngeom, "nu", mm.nu)
print("torso top z (torso frame)", round(float(ztop), 3), "head center", np.round(head.pos, 3))
for r in report:
  print("  ", *r)
