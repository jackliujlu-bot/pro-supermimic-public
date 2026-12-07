"""Get-up as proposed for RPO: lying on the back / front -> slowly interpolate the joints (PD targets, no policy)
to the first frame of a get-up clip -> the SuperMimic tracker plays the clip -> blend to the standing pose.
No rolling over: the clip is chosen by which side the robot lies on (supine / prone).

  candidates PACK [PACK ...] --out DIR        list + extract lying->standing clips from packed sets
  eval --clips C.npz ... --kind supine|prone --floor hard|mat|rough --trials N --out J.json [--frames DIR]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BAD = ("crutch", "cane", "chair", "bench", "stool", "box", "ladder", "wheel", "walker", "table", "bed", "sofa", "couch")


def grav_b(quat):  # projected gravity, wxyz
  w, x, y, z = quat
  R = np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])
  return R.T @ np.array([0, 0, -1.0])


def lying_kind(quat, z):
  g = grav_b(quat)
  if z > 0.35: return None
  if g[0] < -0.75: return "supine"
  if g[0] > 0.75: return "prone"
  return None


def candidates(packs, out):
  F = ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel")
  rows = []
  os.makedirs(out, exist_ok=True)
  for pack in packs:
    mn = json.load(open(os.path.join(pack, "motion_names.json")))
    ends = np.load(os.path.join(pack, "motion_ends.npy")); starts = np.r_[0, ends[:-1]]
    arr = {k: np.load(os.path.join(pack, f"{k}.npy"), mmap_mode="r") for k in F}
    jn = json.load(open(os.path.join(pack, "joint_names.json")))
    for i, n in enumerate(mn):
      if any(b in n.lower() for b in BAD): continue
      s, e = starts[i], ends[i]
      if not 100 <= e - s <= 600: continue
      z0, z1 = float(arr["root_pos_w"][s, 2]), float(arr["root_pos_w"][e - 1, 2])
      kind = lying_kind(np.asarray(arr["root_quat_w"][s]), z0)
      if kind is None or z1 < 0.66 or grav_b(np.asarray(arr["root_quat_w"][e - 1]))[2] > -0.93: continue
      # must start lying still (the robot is placed there by interpolation)
      if np.abs(np.asarray(arr["joint_vel"][s:s + 10])).max() > 1.5: continue
      rows.append((kind, n, (e - s) / 50, pack))
      np.savez(os.path.join(out, n + ".npz"), joint_names=np.array(jn), fps=np.array([50.0]),
               **{k: np.asarray(arr[k][s:e]) for k in F})
  for r in sorted(rows): print(*r)
  json.dump(rows, open(os.path.join(out, "list.json"), "w"))


def evaluate(a):
  import sim2sim as S
  from unified import RefTimeline, TrackerPolicy, load_clip
  S.SOFT, S.TERRAIN = {"hard": (None, None), "mat": (0.5, None), "foam": (1.0, None), "rough": (None, 0.015)}[a.floor]
  here = os.path.dirname(os.path.abspath(__file__))
  stand = load_clip(os.path.join(here, "motions", "lafan_prone.npz"))
  S.STAND_POSES.append(stand["q"][-1].astype(np.float32))  # the tracker stands in this pose
  res = []
  for cp in a.clips:
    clip = load_clip(cp)
    for t in range(a.trials):
      seed = a.seed_base + t
      rng = np.random.default_rng(seed); S.TERRAIN_SEED = seed
      sim = S.Sim(rng)
      qpos, _ = S.initial_pose(a.kind, rng)
      sim.set_state(qpos); sim.settle_passive(1.5)
      s = sim.state(); q_from = s.q.astype(float).copy(); q0 = clip["q"][0]
      fr = []
      n = int(a.interp / 0.02)
      tau_peak = 0.0
      for k in range(n + int(0.5 / 0.02)):  # cosine interpolation, then hold 0.5 s
        u = min(1.0, k / n); w = 0.5 - 0.5 * np.cos(np.pi * u)
        sim.apply(q_from + w * (q0 - q_from))
        if k % 2 == 0: fr.append(sim.d.qpos.copy())
      interp_hw = sim.hw_metrics()
      s = sim.state()
      tl = RefTimeline(); tl.reset_pose(s.q.astype(float), s.quat.astype(float), "getup_blend")
      tl.append_blend(clip["q"][0], clip["quat"][0], 0.3, label="getup_blend")
      tl.append_clip(clip, label="getup")
      tl.append_blend(stand["q"][-1], stand["quat"][-1], 1.0, label="stand")
      tr = TrackerPolicy(a.tracker); tr.start(s, tl)
      err, k, held, ok = [], 0, 0, False
      while k < len(tl.label) + 150:
        s = sim.state()
        if not tl.at_end:
          err.append(float(np.sqrt(np.mean((s.q - tl.q[tl.t]) ** 2))))
        sim.apply(tr.act(s, tl)); tl.advance(); k += 1
        if k % 2 == 0: fr.append(sim.d.qpos.copy())
        held = held + 1 if (tl.at_end and S.stable(sim, s)) else 0
        if held >= 50: ok = True; break
      hw = sim.hw_metrics()
      r = dict(clip=clip["name"], seed=seed, ok=ok, t_total=round(len(fr) * 0.04, 2), err_p95=round(float(np.percentile(err, 95)), 3),
               err_max=round(max(err), 3), pelvis_end=round(sim.pelvis_z, 3), **hw, interp_torque=interp_hw["max_torque_ratio"])
      res.append(r); print(json.dumps(r), flush=True)
      if a.frames:
        os.makedirs(a.frames, exist_ok=True); np.save(os.path.join(a.frames, f"{clip[name]}_{a.floor}_{seed}.npy"), np.array(fr))
  json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
  ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
  c = sp.add_parser("candidates"); c.add_argument("packs", nargs="+"); c.add_argument("--out", required=True)
  e = sp.add_parser("eval"); e.add_argument("--clips", nargs="+", required=True); e.add_argument("--kind", required=True)
  e.add_argument("--floor", default="hard"); e.add_argument("--trials", type=int, default=4); e.add_argument("--seed-base", type=int, default=7000)
  e.add_argument("--interp", type=float, default=3.0); e.add_argument("--tracker", default="policies/tracker.onnx")
  e.add_argument("--out", required=True); e.add_argument("--frames", default="")
  a = ap.parse_args()
  if a.cmd == "candidates": candidates(a.packs, a.out)
  else: evaluate(a)
