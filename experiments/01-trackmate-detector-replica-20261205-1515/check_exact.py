"""Step 2: compare the TrackMate-port detector with the reference spot-by-spot on a few frames."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.io import load_movie, load_reference
from dictytrack.trackmate_detector import detect_frame

mov = load_movie("timeconvol"); T = mov.shape[0]
ref = load_reference("trial_5").spots
frames = [int(a) for a in (sys.argv[1:] or [0, 500, 1000, 2000, 3000, 3500, 3999])]
tot = dict(n_ref=0, exact_pos=0, exact_area=0, exact_q=0, within_0p1=0)
for f in frames:
    t0 = time.time()
    det, _ = detect_frame(np.asarray(mov[T - 1 - f]), f)
    dt = time.time() - t0
    rf = ref[ref.FRAME == f]
    d, j = cKDTree(det[["POSITION_X", "POSITION_Y"]].to_numpy()).query(rf[["POSITION_X", "POSITION_Y"]].to_numpy())
    m = det.iloc[j]
    ex = d < 1e-6
    tot["n_ref"] += len(rf); tot["exact_pos"] += int(ex.sum()); tot["within_0p1"] += int((d < 0.1).sum())
    tot["exact_area"] += int((np.isclose(m.AREA.to_numpy(), rf.AREA.to_numpy()) & ex).sum())
    tot["exact_q"] += int((m.QUALITY.to_numpy() == rf.QUALITY.to_numpy()).sum())
    print(f"frame {f}: n_det={len(det)} n_det(area>=19)={(det.AREA>=18.99).sum()} n_ref={len(rf)} exact_pos={ex.mean():.3f} "
          f"q_eq={np.mean(m.QUALITY.to_numpy()==rf.QUALITY.to_numpy()):.3f} median_d={np.median(d):.2e} t={dt:.2f}s", flush=True)
print(tot)
