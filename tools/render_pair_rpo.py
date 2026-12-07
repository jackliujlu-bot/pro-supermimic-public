"""Side-by-side video: G1 source clip (left) vs RPO retarget (right), kinematic replay on a floor.

usage: MUJOCO_GL=egl python render_pair_rpo.py OUT.mp4 G1_CLIPS RPO_CLIPS rel1 [rel2 ...]
(rel without extension, e.g. 230413/dance_hiphop_dab_R_fast_002__A316_M)
"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
RPO_XML = os.path.join(HERE, "..", "rpolab", "assets", "rpo_sm.xml")
H, W, FPS = 400, 360, 25


def with_floor(spec):
  s = mujoco.MjSpec()
  s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 960
  s.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
  s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], rgba=[0.35, 0.4, 0.45, 1])
  s.worldbody.add_frame().attach_body(spec.worldbody.first_body(), "r/", "")
  return s.compile()


def main():
  out, gdir, rdir, *rels = sys.argv[1:]
  from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec
  models = [with_floor(get_spec()), with_floor(mujoco.MjSpec.from_file(RPO_XML))]
  rens = [mujoco.Renderer(m, H, W) for m in models]
  datas = [mujoco.MjData(m) for m in models]
  opt = mujoco.MjvOption()
  opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]
  frames = []
  for rel in rels:
    zs = [np.load(os.path.join(gdir, rel + ".npz")), np.load(os.path.join(rdir, rel + ".npz"))]
    T = min(len(z["joint_pos"]) for z in zs)
    for k in range(0, T, 2):
      tiles = []
      for m, d, ren, z, lab in zip(models, datas, rens, zs, ("G1", "RPO")):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = z["root_pos_w"][k], z["root_quat_w"][k], z["joint_pos"][k]
        mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera()
        cam.lookat = [d.qpos[0], d.qpos[1], 0.5]
        cam.distance, cam.azimuth, cam.elevation = 2.6, 135, -15
        ren.update_scene(d, cam, opt)
        img = Image.fromarray(ren.render())
        g = ImageDraw.Draw(img)
        g.text((6, 6), f"{lab}  {os.path.basename(rel)}  {k / 50:.1f}s", fill=(255, 255, 0))
        tiles.append(np.asarray(img))
      frames.append(np.concatenate(tiles, 1))
  imageio.mimsave(out, frames, fps=FPS, macro_block_size=8)
  print("saved", out, len(frames), "frames")


if __name__ == "__main__":
  main()
