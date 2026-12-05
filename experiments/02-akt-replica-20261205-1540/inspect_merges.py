"""Diagnostics: concrete examples of segment-stage disagreements with the reference."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.io import load_reference
R = sys.argv[1]; e = pd.read_parquet(f"{R}/edges.parquet"); s = pd.read_parquet(f"{R}/spots.parquet").set_index("ID")
ref = load_reference("trial_5"); re_ = ref.edges
Rset = set(zip(re_.SPOT_SOURCE_ID, re_.SPOT_TARGET_ID)); Oset = set(zip(e.SPOT_SOURCE_ID, e.SPOT_TARGET_ID))
rin = re_.groupby("SPOT_TARGET_ID").SPOT_SOURCE_ID.apply(list).to_dict(); rout = re_.groupby("SPOT_SOURCE_ID").SPOT_TARGET_ID.apply(list).to_dict()
oin = e.groupby("SPOT_TARGET_ID").SPOT_SOURCE_ID.apply(list).to_dict(); oout = e.groupby("SPOT_SOURCE_ID").SPOT_TARGET_ID.apply(list).to_dict()
cost = dict(zip(zip(e.SPOT_SOURCE_ID, e.SPOT_TARGET_ID), e.LINK_COST))
seg = e[e.STAGE == "segment"].copy()
seg["in_ref"] = [(a, b) in Rset for a, b in zip(seg.SPOT_SOURCE_ID, seg.SPOT_TARGET_ID)]
seg["is_merge"] = [len(oin.get(b, [])) >= 2 for b in seg.SPOT_TARGET_ID]
seg["is_split"] = [len(oout.get(a, [])) >= 2 for a in seg.SPOT_SOURCE_ID]
print(seg.groupby(["is_merge", "is_split", "in_ref"]).size())
ro = sorted(Rset - Oset); print("ref-only edges:", len(ro))
d = lambda a, b: np.hypot(s.POSITION_X[a] - s.POSITION_X[b], s.POSITION_Y[a] - s.POSITION_Y[b])
for a, b in ro[:8]:
    print(f" REF {a}->{b} f{s.FRAME.get(a)}->{s.FRAME.get(b)} d={d(a,b):.2f} | ref in(b)={rin.get(b)} out(a)={rout.get(a)} | ours in(b)={oin.get(b)} out(a)={oout.get(a)}")
x = seg[(seg.is_merge) & (~seg.in_ref)].head(8)
print("our merge edges not in ref:")
for a, b in zip(x.SPOT_SOURCE_ID, x.SPOT_TARGET_ID):
    print(f" OURS {a}->{b} d={np.sqrt(cost[(a,b)]):.2f} | ref in(b)={rin.get(b)} out(a)={rout.get(a)} in(a)={rin.get(a)} | ours in(b)={oin.get(b)}")
