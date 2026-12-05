"""Step 3: run the TrackMate-port detector on all frames of the reversed timeconvol stack
and score it against every reference spot."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.io import load_movie, load_reference
from dictytrack.trackmate_detector import detect_movie
from dictytrack.run import run_dir, dump_json, provenance

EXP = Path(__file__).resolve().parent
out = run_dir(EXP, "detect_all")
mov = load_movie("timeconvol"); T = mov.shape[0]
t0 = time.time()
det = detect_movie(mov, ((T - 1 - f, f) for f in range(T)), threshold=99.0, n_jobs=16)
el = time.time() - t0
det.to_parquet(out / "spots_all.parquet")
ref = load_reference("trial_5").spots
exact = np.zeros(len(ref), bool); dq = np.zeros(len(ref), bool)
det_in_ref = np.zeros(len(det), bool)
dg = {f: g for f, g in det.groupby("FRAME")}
for f, rf in ref.groupby("FRAME"):
    g = dg[f]
    d, j = cKDTree(g[["POSITION_X", "POSITION_Y"]].to_numpy()).query(rf[["POSITION_X", "POSITION_Y"]].to_numpy())
    ok = (d < 1e-6) & np.isclose(g.AREA.to_numpy()[j], rf.AREA.to_numpy())
    exact[rf.index.to_numpy()[ok]] = True
    dq[rf.index.to_numpy()] = g.QUALITY.to_numpy()[j] == rf.QUALITY.to_numpy()
    det_in_ref[g.index.to_numpy()[j[ok]]] = True
filt = det.AREA >= 19 - 1e-6
res = {
    "provenance": provenance(), "seconds": el, "n_detected": len(det), "n_detected_area_ge_19": int(filt.sum()),
    "n_ref": len(ref), "ref_reproduced_exactly": float(exact.mean()), "n_ref_not_reproduced": int((~exact).sum()),
    "quality_equal_frac": float(dq.mean()),
    "ours_area_ge_19_not_in_ref": int((filt & ~det_in_ref).sum()),
    "ours_area_lt_19_in_ref": int((~filt & det_in_ref).sum()),
    "ref_min_area": float(ref.AREA.min()),
}
ref.loc[~exact].to_csv(out / "ref_not_reproduced.csv", index=False)
det.loc[filt & ~det_in_ref].to_parquet(out / "ours_not_in_ref.parquet")
dump_json(res, out / "summary.json")
print(res)
