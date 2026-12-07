#!/usr/bin/env python3
"""Filter retargeted RPO clips and pack them for mjlab's MotionLoader (same layout as fix_and_pack.py).

RPO's arms and ankles are DM4340P (no-load 10.5 rad/s), much slower than G1's. A clip whose joint
speed exceeds VEL_FACTOR x no-load speed is first smoothed in time (joint angles only, the root
trajectory is untouched) with the smallest Gaussian sigma <= SIGMA_MAX frames that brings every
joint under the limit (as the G1 backflip data prep did). It is dropped when (a) even that is not
enough for more than VEL_FRAMES consecutive frames, or (b) the retarget missed the feet
(foot_err_p99 > FOOT_P99 or foot_err_mean > FOOT_MEAN; FOOT_P99_FLOOR for get-up / lying clips).
Ground handling already happened in retarget_g1_to_rpo.py.

Usage: python -I pack_rpo.py --r1 data/rpo_bones50 --out data/rpo_pack_main [--list extra.csv]
"""
from __future__ import annotations

import argparse
import functools
import multiprocessing as mp
import json
import os
import re

import numpy as np
import pandas as pd

FIELDS = ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel")
FPS = 50.0
VEL_FACTOR = 1.2
SIGMAS = (0.75, 1.0, 1.5, 2.0, 2.5, 3.0)
VEL_FRAMES = 3
# (env overrides are only for the floor-pool pack, which needs valid RPO poses rather than a close human match)
FOOT_P99 = float(os.environ.get("RPO_PACK_FOOT_P99", 0.25))  # worst-1% foot miss; brief misses in fast dance steps are fine
FOOT_MEAN = float(os.environ.get("RPO_PACK_FOOT_MEAN", 0.035))  # mean foot miss (m)
FOOT_P99_FLOOR = float(os.environ.get("RPO_PACK_FOOT_P99", 0.25))  # get-up / lying clips
FLOOR_PAT = re.compile(r"stand_up|lying|faint|get_up|getup|fall")
VEL_LIMIT = {".*_thigh_.*": 20.9, ".*_knee.*": 20.9, "torso_joint": 20.9,
             ".*_ankle_.*": 10.5, ".*_arm_.*": 10.5, ".*_elbow_.*": 10.5}


def limits(names):
  out = []
  for n in names:
    v = [lim for pat, lim in VEL_LIMIT.items() if re.fullmatch(pat, n)]
    assert len(v) == 1, n
    out.append(v[0])
  return np.array(out)


def longest_run(mask):
  best = cur = 0
  for v in mask:
    cur = cur + 1 if v else 0
    best = max(best, cur)
  return best


def load_one(item, r1):
  rel, foot_p99, foot_mean, frames = item
  with np.load(os.path.join(r1, "clips", rel[:-4] + ".npz")) as z:
    c = {k: z[k] for k in (*FIELDS, "joint_names")}
  jn = c["joint_names"].tolist()
  c["joint_names"] = jn
  lim = VEL_FACTOR * limits(jn)
  over = np.abs(c["joint_vel"]) > lim
  sigma = 0.0
  if over.any():
    from scipy.ndimage import gaussian_filter1d
    jp0 = c["joint_pos"].astype(np.float64)
    for sg in SIGMAS:
      jp = gaussian_filter1d(jp0, sg, axis=0, mode="nearest")
      jv = np.gradient(jp, 1.0 / FPS, axis=0)
      if not (np.abs(jv) > lim).any():
        break
    over = np.abs(jv) > lim
    c["joint_pos"], c["joint_vel"], sigma = jp.astype(np.float32), jv.astype(np.float32), sg
  run = longest_run(over.any(1))
  reason = ""
  if run > VEL_FRAMES:
    reason = "joint_vel:" + jn[int(over.sum(0).argmax())]
  elif foot_p99 > (FOOT_P99_FLOOR if FLOOR_PAT.search(rel) else FOOT_P99) or foot_mean > FOOT_MEAN:
    reason = "foot_err"
  row = dict(rel=rel, frames=frames, over_run=run, sigma=sigma, dropped=reason)
  return rel, (None if reason else c), row


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--r1", required=True, help="retarget output dir (clips/, stats.csv)")
  ap.add_argument("--out", required=True)
  ap.add_argument("--workers", type=int, default=32)
  ap.add_argument("--list", default="", help="optional csv with column rel to restrict to")
  a = ap.parse_args()
  st = pd.read_csv(os.path.join(a.r1, "stats.csv"))
  if a.list:
    st = st[st.rel.isin(pd.read_csv(a.list).rel)]
  st = st.sort_values("rel")
  os.makedirs(a.out, exist_ok=True)
  parts = {k: [] for k in FIELDS}
  lengths, names, rows = [], [], []
  joint_names = None
  todo = [(r.rel, float(r.foot_err_p99), float(r.foot_err_mean), int(r.frames)) for r in st.itertuples()]
  with mp.get_context("fork").Pool(a.workers) as pool:
    for i, (rel, c, row) in enumerate(pool.imap(functools.partial(load_one, r1=a.r1), todo, chunksize=32)):
      rows.append(row)
      if c is None:
        continue
      jn = c.pop("joint_names")
      if joint_names is None:
        joint_names = jn
      assert jn == joint_names
      for k in FIELDS:
        parts[k].append(c[k])
      lengths.append(len(c["joint_pos"]))
      names.append(os.path.splitext(os.path.basename(rel))[0])
      if (i + 1) % 10000 == 0:
        print(f"{i+1}/{len(st)} kept={len(names)}", flush=True)
  for k in FIELDS:
    np.save(os.path.join(a.out, f"{k}.npy"), np.concatenate(parts[k]))
  np.save(os.path.join(a.out, "motion_ends.npy"), np.cumsum(lengths))
  np.save(os.path.join(a.out, "fps.npy"), np.array([FPS]))
  json.dump(joint_names, open(os.path.join(a.out, "joint_names.json"), "w"))
  json.dump(names, open(os.path.join(a.out, "motion_names.json"), "w"))
  rep = pd.DataFrame(rows)
  rep.to_csv(os.path.join(a.out, "filter.csv"), index=False)
  print(rep.dropped.str.split(":").str[0].value_counts().to_dict())
  print(f"packed {len(names)} / {len(st)} clips, {sum(lengths)} frames ({sum(lengths)/FPS/3600:.2f} h) -> {a.out}",
        flush=True)


if __name__ == "__main__":
  main()
