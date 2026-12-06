"""Touch-and-go: LEAVE events from the same cluster shortly after a JOIN, at nearly the same place."""
import sys, numpy as np, pandas as pd
from pathlib import Path
R = Path(sys.argv[1]); W = int(sys.argv[2]) if len(sys.argv) > 2 else 10
ev = pd.read_parquet(R / "events.parquet"); cells = pd.read_parquet(R / "cells.parquet").set_index("ID")
j = ev[ev.EVENT == "JOIN"].copy(); l = ev[ev.EVENT == "LEAVE"].copy()
for d in (j, l):
    p = cells.loc[d.CELL_SPOT_ID]; d["x"], d["y"] = p.POSITION_X.to_numpy(), p.POSITION_Y.to_numpy()
j["cl"] = j.TO; l["cl"] = l.FROM
m = l.merge(j[["cl", "FRAME", "x", "y"]], on="cl", suffixes=("", "_j"))
m = m[(m.FRAME - m.FRAME_j > 0) & (m.FRAME - m.FRAME_j <= W) & (np.hypot(m.x - m.x_j, m.y - m.y_j) <= 5)]
tg = m.drop_duplicates("CELL_SPOT_ID")
print(f"{R.name}: {len(l)} LEAVE events, {len(tg)} ({len(tg)/max(len(l),1):.1%}) are touch-and-go "
      f"(within {W} frames and 5 px of a JOIN into the same cluster)")
