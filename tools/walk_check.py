import numpy as np, sys
for f in sys.argv[1:]:
  z = np.load(f); t = z["t"]; sm = z["sup"]; tg = z["tgt"]; pos = z["pos"]; quat = z["quat"]
  up = 1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
  jump = np.abs(np.diff(tg, axis=0)).max(1)
  walk = sm == 7
  segs = []; i = 0
  while i < len(sm):
    if walk[i]:
      j = i
      while j < len(sm) and walk[j]: j += 1
      segs.append(float(np.linalg.norm(pos[j - 1, :2] - pos[i, :2]))); i = j
    else: i += 1
  trans = np.isin(sm[1:], [5, 6, 8, 9]) | np.isin(sm[:-1], [5, 6, 8, 9])
  print(f"{f}: walk segs dist {np.round(segs, 2).tolist()} | max tgt jump/tick transitions {jump[trans].max():.3f} "
        f"walk {jump[walk[1:]].max():.3f} dance/stand {jump[(sm[1:]==2)&(sm[:-1]==2)].max():.3f} | min upright after t=16 "
        f"{up[t > 16].min():.3f} | min z after 16 {pos[t > 16, 2].min():.3f} | end z {pos[-1, 2]:.3f}")
