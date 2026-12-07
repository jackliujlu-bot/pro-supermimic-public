#!/usr/bin/env python3
"""Render G1 and RPO at zero joint angles (front + side), RPO also with collision geoms. -> PNG."""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RPO = os.path.join(HERE, "..", "rpolab", "assets", "rpo_sm.xml")
out = sys.argv[1]


def scene(spec_robot, name):
  s = mujoco.MjSpec()
  s.visual.global_.offwidth = 1280
  s.visual.global_.offheight = 960
  s.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
  s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.3, 0.35, 0.4, 1])
  f = s.worldbody.add_frame()
  f.attach_body(spec_robot.worldbody.first_body(), name + "/", "")
  return s.compile()


def shots(m, groups, z):
  d = mujoco.MjData(m)
  d.qpos[2] = z
  mujoco.mj_forward(m, d)
  r = mujoco.Renderer(m, 640, 480)
  opt = mujoco.MjvOption()
  for i in range(6):
    opt.geomgroup[i] = 1 if i in groups else 0
  imgs = []
  for az in (180, 90):
    cam = mujoco.MjvCamera()
    cam.lookat = [0, 0, z * 0.75]
    cam.distance = 2.0
    cam.azimuth = az
    cam.elevation = -5
    r.update_scene(d, cam, opt)
    imgs.append(r.render())
  return np.concatenate(imgs, 1)


from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec as g1_spec

g1 = scene(g1_spec(), "g1")
rs = mujoco.MjSpec.from_file(RPO)
rpo = scene(rs, "rpo")
rows = [shots(g1, (0, 1, 2), 0.793), shots(rpo, (0, 2), 0.75 + 0.03), shots(rpo, (0, 3), 0.78)]
Image.fromarray(np.concatenate(rows, 0)).save(out)
print("saved", out)
