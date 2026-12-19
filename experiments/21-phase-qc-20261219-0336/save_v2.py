"""Save exp 21's stricter validity (V2) for downstream experiments, and recompute wave speed / period / area per
time window under V2 (exp 19's late-movie values were computed on patches that are mostly at noise level).
Deterministic: same field and random seed as qc_run.py. Writes runs/<ts>-v2-<movie>/valid_v2.npz (valid_v2, ring
phase validity) + windows_v2.csv. usage: save_v2.py MOVIE"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qc_lib as Q
from qc_run import qc_valid
from dictytrack.run import dump_json, provenance, run_dir
m = sys.argv[1]; out = run_dir(HERE, f"v2-{m}")
F = Q.compute_field(m); F.pop("labels"); V = qc_valid(F, np.random.default_rng(21)); z = F["z"]; T = z.shape[0]
zr, cr = Q.ring_field(z, V["v2"])
np.savez_compressed(out / "valid_v2.npz", valid_v2=V["v2"], ring_ok=cr >= 8, A95=V["A95"], R95=V["R95"])
ux, uy, so, k, okd = Q.directions(z, V["v2"], 7)
spd = np.where(okd & (k > 1e-4) & (so > 0), so / np.maximum(k, 1e-6) * 8 * Q.UM / Q.SEC * 60, np.nan)
per = np.where(V["v2"] & (Q.WF.cplx_grad(z)[2] > 0), 2 * np.pi / np.maximum(Q.WF.cplx_grad(z)[2], 1e-6) * Q.SEC / 60, np.nan)
field_area = (~F["exb"]).sum(); rows = []
for lo in range(0, T, 250):
    w = slice(lo, min(lo + 250, T))
    rows.append({"frames": f"{lo}-{min(lo + 250, T)}", "area_V2": round(float(V["v2"][w].reshape(-1, z.shape[1] * z.shape[2]).sum(1).mean() / field_area), 3),
                 "speed_med_um_min": round(float(np.nanmedian(spd[w])), 1) if np.isfinite(spd[w]).sum() > 500 else None,
                 "speed_iqr": [round(float(np.nanpercentile(spd[w], 25)), 1), round(float(np.nanpercentile(spd[w], 75)), 1)] if np.isfinite(spd[w]).sum() > 500 else None,
                 "period_med_min": round(float(np.nanmedian(per[w])), 2) if np.isfinite(per[w]).sum() > 500 else None, "n_speed": int(np.isfinite(spd[w]).sum())})
df = pd.DataFrame(rows); df.to_csv(out / "windows_v2.csv", index=False); print(m); print(df.to_string(index=False))
dump_json({"provenance": provenance(), "movie": m, "A95": V["A95"], "R95": V["R95"], "windows": rows}, out / "summary.json")
