"""Step 1: (a) background / noise estimates per movie over time; (b) calibrate cluster_delta so that relative cluster
masks (residual > delta, >= 300 px) best reproduce the threshold-99 cluster masks on Capture 4."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from relative_detect import RelParams, frame_stats, cluster_labels
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir

out = run_dir(HERE, "calibrate"); p = RelParams()
rows = []
for name in ["timeconvol", "5_1_timeconvol", "5_2_timeconvol", "31_2_timeconvol"]:
    m = load_movie(name); T = m.shape[0]
    for f in list(range(0, T, 250)) + [T - 1]:
        img = np.asarray(m[f]); B, r, sig = frame_stats(img, p)
        rows.append({"movie": name, "frame": f, "median": float(np.median(img)), "B_median": float(np.median(B)),
                     "B_p5": float(np.percentile(B, 5)), "B_p95": float(np.percentile(B, 95)), "sigma": sig})
st = pd.DataFrame(rows); st.to_csv(out / "frame_stats.csv", index=False)
print(st.round(1).to_string(index=False))

m = load_movie("timeconvol")
def thr99_mask(img):
    lab, n = ndi.label(img > 99, structure=ndi.generate_binary_structure(2, 1))
    sizes = np.bincount(lab.ravel(), minlength=n + 1); big = np.nonzero(sizes >= p.cluster_min_area)[0]
    return np.isin(lab, big[big > 0])
res = []
frames = range(0, 4000, 50)
ref = {f: thr99_mask(np.asarray(m[f])) for f in frames}
stats = {f: frame_stats(np.asarray(m[f]), p) for f in frames}
for delta in [70, 75, 80, 85, 89, 95, 100]:
    q = RelParams(cluster_delta=delta); inter = union = 0
    for f in frames:
        cl, *_ = cluster_labels(stats[f][1], q)
        a, b = ref[f], cl > 0
        inter += (a & b).sum(); union += (a | b).sum()
    res.append({"cluster_delta": delta, "IoU_vs_thr99": inter / union})
cal = pd.DataFrame(res); cal.to_csv(out / "cluster_delta_calibration.csv", index=False)
print(cal.round(4).to_string(index=False))
best = cal.loc[cal.IoU_vs_thr99.idxmax()]
dump_json({"provenance": provenance(), "best_cluster_delta": best.to_dict()}, out / "summary.json")
print("best", best.to_dict())
