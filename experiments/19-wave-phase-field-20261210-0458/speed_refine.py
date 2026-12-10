"""Noise-bias correction of the phase-gradient wave speed (exp 19).

The first estimate speed = omega / |grad phi| per patch came out ~2x below the independent cross-correlation speed
(31_2: median 158 vs 315 um/min on matched patches). Phase noise adds a random component to grad phi; its MAGNITUDE is
then biased upward (E|g|^2 = |g_true|^2 + noise^2), so speed is biased low. Averaging the gradient VECTOR (and omega)
over a W x W patch neighbourhood (valid-weighted) before taking the magnitude cancels the random part.
Writes speed_refined.npz (speed, direction per patch/frame for each W) and speed_refine.csv (comparison with the
cross-correlation check). usage: speed_refine.py RUN_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dictytrack.run import dump_json
R = Path(sys.argv[1]); d = np.load(R / "field.npz"); vg = d["valid_grad"]
gx, gy, om = (d[k].astype(np.float32) for k in ("grad_x", "grad_y", "omega"))
B = int(d["block"]); CONV = B * 3.731309 / 15 * 60
chk = pd.read_csv(R / "speed_check.csv"); rows = []; out = {}
for W in [1, 3, 5, 7]:
    w = vg.astype(np.float32)
    if W > 1:
        f = lambda a: ndi.uniform_filter(np.where(vg, a, 0), (0, W, W)); cnt = ndi.uniform_filter(w, (0, W, W))
        sx, sy, so = f(gx) / np.maximum(cnt, 1e-6), f(gy) / np.maximum(cnt, 1e-6), f(om) / np.maximum(cnt, 1e-6); ok = vg & (cnt > 0.5)
    else:
        sx, sy, so, ok = gx, gy, om, vg
    k = np.hypot(sx, sy); spd = np.where(ok & (k > 1e-4) & (so > 0), so / np.maximum(k, 1e-6) * CONV, np.nan).astype(np.float32)
    ux, uy = (-sx / np.maximum(k, 1e-9)).astype(np.float16), (-sy / np.maximum(k, 1e-9)).astype(np.float16)
    out[f"speed_W{W}"] = spd; out[f"dir_x_W{W}"] = ux; out[f"dir_y_W{W}"] = uy
    ps, cd = [], []
    for r in chk.itertuples():
        sl = slice(r.t - 60, r.t + 60); s_ = spd[sl, r.i, r.j]; g = ok[sl, r.i, r.j]
        ps.append(np.nanmedian(s_) if np.isfinite(s_).any() else np.nan)
        if g.any():
            vx, vy = float(ux[sl, r.i, r.j][g].astype(np.float32).mean()), float(uy[sl, r.i, r.j][g].astype(np.float32).mean())
            # direction from the cross-correlation: recompute from the stored phase-free speed check is not kept per vector, so compare via cos stored? store below
            cd.append((vx, vy))
        else:
            cd.append((np.nan, np.nan))
    chk[f"phase_speed_W{W}"] = ps; chk[f"dirx_W{W}"] = [c[0] for c in cd]; chk[f"diry_W{W}"] = [c[1] for c in cd]
    rows.append({"W": W, "speed_med_all": float(np.nanmedian(spd)), "matched_phase_speed_med": float(np.nanmedian(ps)), "xcorr_speed_med": float(chk.xcorr_speed.median()),
                 "ratio_med": float(np.nanmedian(np.array(ps) / chk.xcorr_speed.to_numpy()))})
np.savez_compressed(R / "speed_refined.npz", **out); chk.to_csv(R / "speed_refine.csv", index=False)
df = pd.DataFrame(rows); print(df.round(3).to_string()); dump_json({"rows": rows}, R / "speed_refine.json")
