import json, glob, collections, sys, numpy as np
O = sys.argv[1]
for n in ["hard", "mat", "rough", "foam"]:
  tot = ok = 0; ts = []; tq = []; d = {}
  for f in sorted(glob.glob(f"{O}/A_{n}_*.json")):
    r = json.load(open(f))["results"]; k = f.split("_")[-1][:-5]; good = sum(x["ok"] for x in r); d[k] = f"{good}/{len(r)}"
    tot += len(r); ok += good; ts += [x["t_stand"] for x in r if x["t_stand"]]; tq += [x["max_torque_ratio"] for x in r]
    for x in r:
      if not x["ok"]: print("   FAIL", n, k, x["seed"], x["final_pelvis_z"], x["path"][-170:])
  if tot: print(f"A {n}: {ok}/{tot} t_stand mean {np.mean(ts):.1f} max {max(ts):.1f} torque p95 {np.percentile(tq, 95):.2f}", d)
  rs = [x for f in glob.glob(f"{O}/C_{n}_*.json") for x in json.load(open(f))["results"] if x["scenario"].startswith("dance")]
  if rs:
    print(f"C {n}: {sum(x['ok'] for x in rs)}/{len(rs)}", dict(collections.Counter((x["scenario"], x["ok"]) for x in rs)))
    for x in rs:
      if not x["ok"]: print("   FAIL C", n, x["seed"], x["path"][-170:])
