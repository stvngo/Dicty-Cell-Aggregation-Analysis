"""Relative contrast (background - cell) / background of the temporal-noise detections (exp 16): dense frames (where
the extra detections are visibly cells) vs sparse late frames (where the extra detections sit on near-uniform
background). Split by whether exp 14's spatial-noise detector also found the spot (within 2 px)."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from dic_track import DICParams, detect_cells, load_exclude
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
out = run_dir(HERE, "rel_contrast"); rows = []; R = []
cases = [("5_2_dic", 400, "dense"), ("5_1_dic", 400, "dense"), ("31_2_dic", 300, "dense"), ("5_2_dic", 1900, "streams"),
         ("5_1_dic", 2000, "streams"), ("5_2_dic", 3600, "sparse"), ("31_2_dic", 2850, "sparse"), ("5_1_dic", 3800, "sparse")]
for m, f, kind in cases:
    st = np.asarray(load_movie(m)[f - 1:f + 2]); ex = load_exclude(m)
    t = detect_cells(st, f, DICParams(noise="temporal")); s = detect_cells(st, f, DICParams(noise="spatial"))
    xi = np.clip(t.POSITION_X.round().astype(int), 0, 511); yi = np.clip(t.POSITION_Y.round().astype(int), 0, 511); t = t[~ex[yi, xi]]
    dd, _ = cKDTree(s[["POSITION_X", "POSITION_Y"]].to_numpy()).query(t[["POSITION_X", "POSITION_Y"]].to_numpy())
    t = t.assign(ALSO_SPATIAL=dd <= 2.0, movie=m, frame=f, kind=kind); R.append(t)
    for g, x in t.groupby("ALSO_SPATIAL"):
        rows.append({"movie": m, "frame": f, "kind": kind, "also_found_by_exp14": bool(g), "n": len(x),
                     **{f"rel_dark_p{q}": round(float(np.percentile(x.REL_DARK, q)), 4) for q in (10, 25, 50, 75)}})
df = pd.DataFrame(rows); df.to_csv(out / "rel_contrast.csv", index=False); print(df.to_string())
A = pd.concat(R); A.to_parquet(out / "detections.parquet")
fig, ax = plt.subplots(1, 3, figsize=(15, 4), dpi=100, sharey=False)
bins = np.linspace(0, .4, 81)
for a, kind in zip(ax, ["dense", "streams", "sparse"]):
    x = A[A.kind == kind]
    a.hist(x[x.ALSO_SPATIAL].REL_DARK, bins, alpha=.6, label="also found by exp 14"); a.hist(x[~x.ALSO_SPATIAL].REL_DARK, bins, alpha=.6, label="only with temporal noise")
    a.set_title(f"{kind} frames", fontsize=9); a.set_xlabel("relative contrast (bg - cell) / bg"); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(out / "rel_contrast.png"); plt.close(fig)
dump_json({"provenance": provenance(), "rows": rows}, out / "summary.json"); print(out)
