"""List retargeted clips whose BONES-SEED body position is on / near the floor (same keywords as build_floor_pool.py).

usage: python -I floor_list.py seed_metadata.csv RETARGET_STATS.csv OUT.csv
"""
import os
import sys

import pandas as pd

meta, stats, out = sys.argv[1:]
m = pd.read_csv(meta, usecols=["move_name", "content_body_position"])
kw = ("lying", "floor", "kneel", "crawl", "all fours", "sitting on heels", "crouch")
fl = set(m[m.content_body_position.astype(str).apply(lambda s: any(k in s for k in kw))].move_name)
st = pd.read_csv(stats)
sel = st[st.rel.apply(lambda r: os.path.basename(r)[:-4] in fl)][["rel"]]
sel.to_csv(out, index=False)
print(f"{len(sel)} floor clips -> {out}")
