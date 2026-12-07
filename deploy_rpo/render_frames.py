"""Render saved qpos frames (40 ms apart) of deploy-sim runs as a labelled grid video.
usage: MUJOCO_GL=egl python render_frames.py OUT.mp4 --cells LABEL:FRAMES.npy:FLOOR:SEED ... [--cols 3] [--side]
FLOOR: hard | soft | rough | roughsoft (the uneven floor is rebuilt from SEED, as in the run)."""
import argparse, os, sys
import mujoco, numpy as np, imageio
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2sim as S

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--cells", nargs="+", required=True)
ap.add_argument("--cols", type=int, default=3)
ap.add_argument("--side", action="store_true", help="side view (backflip)")
a = ap.parse_args()
FL = {"hard": (None, None), "soft": (1.0, None), "rough": (None, 0.015), "roughsoft": (0.6, 0.015)}
H, W = 400, 440
font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 20)
cells = []
for c in a.cells:
  label, path, floor, seed = c.split(":")
  S.SOFT, S.TERRAIN = FL[floor]; S.TERRAIN_SEED = int(seed)
  m, _, _ = S.build_model()
  m.stat.extent = 3.0  # far walls inflate the extent -> near clip plane at metres (black frames)
  for g in range(m.ngeom):
    if m.geom_bodyid[g] == 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
      m.geom_rgba[g, 3] = 0.0
    if m.geom_bodyid[g] == 0 and m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD):
      m.geom_matid[g] = -1; m.geom_rgba[g] = [0.55, 0.6, 0.68, 1]
  m.vis.headlight.active = 1; m.vis.headlight.ambient[:] = 0.35; m.vis.headlight.diffuse[:] = 0.65; m.vis.headlight.specular[:] = 0.1
  d = mujoco.MjData(m); r = mujoco.Renderer(m, H, W)
  cam = mujoco.MjvCamera()
  cam.distance, cam.elevation, cam.azimuth = (3.2, -8, 90) if a.side else (3.0, -15, 120)
  fr = np.load(path); imgs = []
  x0 = fr[0, :2].copy()
  for i, q in enumerate(fr):
    d.qpos[:] = q; mujoco.mj_forward(m, d)
    cam.lookat[:] = [*(x0 if a.side else q[:2]), 0.6 if a.side else 0.45]
    r.update_scene(d, cam)
    im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
    dr.text((8, 6), label, fill=(255, 255, 0), font=font)
    dr.text((8, H - 30), f"{i / 25:4.1f} s", fill=(255, 255, 255), font=font)
    imgs.append(np.array(im))
  cells.append(imgs)
n = max(len(c) for c in cells)
blank = np.zeros_like(cells[0][0])
with imageio.get_writer(a.out, fps=25, quality=7) as w:
  for k in range(n):
    tiles = [c[min(k, len(c) - 1)] for c in cells]
    tiles += [blank] * (-len(tiles) % a.cols)
    rows = [np.concatenate(tiles[j:j + a.cols], 1) for j in range(0, len(tiles), a.cols)]
    w.append_data(np.concatenate(rows, 0))
print("->", a.out)
