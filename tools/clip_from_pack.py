"""Extract clips from a packed motion set (exactly what the tracker trained on, smoothing included).
usage: python -I clip_from_pack.py PACK_DIR OUT_DIR NAME [NAME ...]"""
import json, os, sys
import numpy as np
pack, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
F = ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel")
mn = json.load(open(os.path.join(pack, "motion_names.json")))
ends = np.load(os.path.join(pack, "motion_ends.npy")); starts = np.r_[0, ends[:-1]]
arr = {k: np.load(os.path.join(pack, f"{k}.npy"), mmap_mode="r") for k in F}
jn = json.load(open(os.path.join(pack, "joint_names.json")))
os.makedirs(out, exist_ok=True)
for n in names:
  i = mn.index(n); s, e = starts[i], ends[i]
  np.savez(os.path.join(out, n + ".npz"), joint_names=np.array(jn), fps=np.array([50.0]),
           **{k: np.asarray(arr[k][s:e]) for k in F})
  print(n, e - s, "frames")
