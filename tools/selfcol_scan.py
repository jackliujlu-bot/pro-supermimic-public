"""Count self-collision body pairs over random frames of a motion pack (spurious collision primitives
show up as pairs touching in a large share of ordinary poses).
usage: selfcol_scan.py XML PACK_DIR [N=20000]"""
import json, os, sys
from collections import Counter
import mujoco, numpy as np
xml, pack = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
jn = json.load(open(os.path.join(pack, "joint_names.json")))
qadr = [m.jnt_qposadr[m.joint(n).id] for n in jn]
jp = np.load(os.path.join(pack, "joint_pos.npy"), mmap_mode="r")
idx = np.sort(np.random.default_rng(0).choice(len(jp), N, replace=False))
cnt, deep = Counter(), Counter()
for i in idx:
  d.qpos[:] = 0; d.qpos[2] = 2.0; d.qpos[3] = 1.0; d.qpos[qadr] = jp[i]
  mujoco.mj_forward(m, d)
  seen = set()
  for k in range(d.ncon):
    c = d.contact[k]
    b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
    p = tuple(sorted((b1, b2)))
    if p in seen: continue
    seen.add(p); cnt[p] += 1
    if c.dist < -0.01: deep[p] += 1
print(f"{N} frames; pairs in contact (share of frames, share with >1 cm penetration):")
for p, n in cnt.most_common(25):
  print(f"  {p[0]:24s} {p[1]:24s} {n/N:6.3f}  {deep[p]/N:6.3f}")
