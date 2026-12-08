"""Step 2: the temporal background as a VETO on exp 11's combined-rule detections instead of a detector.

Finding of step 1: detecting on the temporal residual (img - 75-min median) fixes static texture (synthetic precision
0.95) but loses half the cells (synthetic recall 0.33-0.38; in the dense carpet the median IS the cells), and on real
movies it only helps 5_2. Here we keep exp 11's detections and drop a spot only if it does not stand out over time:
temporal contrast Gt = (Gaussian-smoothed residual against the temporal median at the spot) / sigma_t, with sigma_t the
lower-tail spread of that residual. Spots with Gt < k are vetoed. Estimated post hoc on the DIC-scored (sampled) frames
of exp 12, so no re-tracking is needed for a first verdict.
"""
import glob, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from temporal_bg import TBParams
sys.path.insert(0, str(HERE.parent / "11-background-relative-detection-20261207-0018"))
from relative_detect import lower_tail_sigma
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir

E12 = HERE.parent / "12-track-filters-dic-20261207-0040/runs"
WIN = {"timeconvol": [(0, 4000), (0, 1250), (1250, 4000)], "5_1_timeconvol": [(0, 4000), (0, 2000), (2000, 4000)],
       "5_2_timeconvol": [(0, 4000), (0, 2400), (2400, 3100), (3100, 4000)], "31_2_timeconvol": [(0, 2964), (0, 1750), (1750, 2964)]}
p = TBParams()
out = run_dir(HERE, "veto_estimate"); rows = []
for m, ws in WIN.items():
    R = [x for x in sorted(glob.glob(str(E12 / f"*-{m}-A_rel_snr1.5_c1_floor40"))) if "superseded" not in x][-1]
    s = pd.read_parquet(R + "/spot_scores.parquet")
    mv = np.asarray(load_movie(m)); T = mv.shape[0]; half = p.window // 2
    gt = np.full(len(s), np.nan)
    for f, idx in s.groupby("FRAME").groups.items():
        lo, hi = max(0, f - half), min(T, f + half + 1)
        B = np.median(mv[np.arange(lo, hi, p.sample_step)].astype(np.float32), axis=0); B = ndi.gaussian_filter(B, 1.0)
        r = mv[f].astype(np.float32) - B; sig = lower_tail_sigma(r, 1.0)
        G = ndi.gaussian_filter(r, p.log_radius / math.sqrt(2))
        w = s.loc[idx]
        gt[s.index.get_indexer(idx)] = G[np.clip(w.POSITION_Y.round().astype(int), 0, 511), np.clip(w.POSITION_X.round().astype(int), 0, 511)] / sig
    s["GT"] = gt
    s.to_parquet(out / f"{m}_scores_with_Gt.parquet")
    for k in [None, 0.0, 0.5, 1.0, 2.0]:
        keep = s if k is None else s[s.GT >= k]
        for lo, hi in ws:
            w = keep[(keep.FRAME >= lo) & (keep.FRAME < hi)]; nf = max(s[(s.FRAME >= lo) & (s.FRAME < hi)].FRAME.nunique(), 1)
            rows.append({"movie": m, "frames": f"{lo}-{hi}", "veto": "none" if k is None else f"Gt>={k}", "spots/fr": round(len(w) / nf), "DIC": round(w.SUPPORTED.mean(), 3)})
    print(m, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv(out / "windows.csv", index=False)
tab = df.pivot_table(index=["movie", "frames"], columns="veto", values=["DIC", "spots/fr"], sort=False)
(out / "windows.md").write_text(tab.to_markdown()); print(tab.to_string())
dump_json({"provenance": provenance(), "window": p.window}, out / "summary.json")
