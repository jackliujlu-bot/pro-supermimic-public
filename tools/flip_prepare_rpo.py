"""Make the retargeted BONES-SEED backflips feasible for the RPO motors (port of the G1 flip_prepare.py).

Difference to G1: RPO's arms and ankles (DM4340P, 10.5 rad/s) are 2x slower than its hips / knees
(DM10010L, 20.9 rad/s), so a single sigma for all joints would blur the leg push-off and tuck just to
slow the arms. Each joint gets the smallest Gaussian sigma (frames, step 0.25, cap SIGMA_CAP) that brings
its peak speed below FRAC x no-load speed. Root position / orientation are untouched (the somersault
itself is unchanged). Skips 'hero_landing' clips and anything that is not a full back somersault.

Usage: python flip_prepare_rpo.py STATS_CSV CLIPS_DIR JOINT_PARAMS_JSON OUT_DIR [--frac 0.9]
Writes OUT_DIR/clips/<date>/<name>.npz and OUT_DIR/keep.csv (column rel).
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

SIGMA_CAP = 8.0
ap = argparse.ArgumentParser()
ap.add_argument("stats"); ap.add_argument("clips"); ap.add_argument("params"); ap.add_argument("out")
ap.add_argument("--frac", type=float, default=0.9)
a = ap.parse_args()
P = json.load(open(a.params))
vlim = np.array(P["vel_limit"])
names = P["joint_names"]
rows = [r for r in csv.DictReader(open(a.stats)) if "/flip_360" in r["rel"] and "hero_landing" not in r["rel"]]
keep = []
for r in rows:
  src = os.path.join(a.clips, r["rel"].rsplit(".", 1)[0] + ".npz")
  z = dict(np.load(src))
  wb = R.from_quat(z["root_quat_w"][:, [1, 2, 3, 0]]).inv().apply(z["root_ang_vel_w"])
  pitch = np.degrees(wb[:, 1].sum() / 50)
  if pitch > -330:
    print("skip (not a full back somersault)", r["rel"], round(pitch)); continue
  q0 = z["joint_pos"].astype(np.float64)
  q = q0.copy()
  sig = np.zeros(len(names))
  for j in range(len(names)):
    s = 0.0
    while np.abs(np.gradient(q[:, j], 1 / 50.0)).max() > a.frac * vlim[j] and s < SIGMA_CAP:
      s += 0.25
      q[:, j] = gaussian_filter1d(q0[:, j], s, mode="nearest")
    sig[j] = s
  qd = np.gradient(q, 1 / 50.0, axis=0)
  ratio = np.abs(qd).max(0) / vlim
  z["joint_pos"] = q.astype(np.float32)
  z["joint_vel"] = qd.astype(np.float32)
  dst = os.path.join(a.out, "clips", r["rel"].rsplit(".", 1)[0] + ".npz")
  os.makedirs(os.path.dirname(dst), exist_ok=True)
  np.savez(dst, **z)
  dev = np.degrees(np.abs(q - q0).max(0))
  leg = slice(0, 12)
  print(f"{r['rel']:40s} pitch {pitch:5.0f}  sigma leg max {sig[leg].max():.2f} arm max {sig[13:].max():.2f}"
        f"  peak qd/vlim {ratio.max():.2f}  pose change leg {dev[leg].max():4.1f} deg arm {dev[13:].max():4.1f} deg")
  keep.append(r["rel"])
with open(os.path.join(a.out, "keep.csv"), "w", newline="") as f:
  w = csv.writer(f); w.writerow(["rel"]); [w.writerow([k]) for k in keep]
print(f"{len(keep)} clips -> {a.out}")
