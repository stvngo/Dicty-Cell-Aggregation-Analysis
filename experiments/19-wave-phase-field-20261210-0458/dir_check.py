"""Direction agreement between the cross-correlation slowness vector (no phase used; recomputed from Re(z), which is
exactly the band-passed signal) and the phase-gradient direction averaged over W x W patches (speed_refine.py), on
the same sub-grid and windows as wave_field.py's speed check (exp 19). usage: dir_check.py RUN_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from wave_field import xcorr_lag
from dictytrack.run import dump_json
R = Path(sys.argv[1]); d = np.load(R / "field.npz"); xb = np.real(d["z"]); valid = d["valid"]
_s = np.load(R / "speed_refined.npz"); s = {k: _s[k] for k in _s.files}   # load once (NpzFile decompresses on every access; first version was far too slow)
T, nb, _ = xb.shape; D = 4; rows = []
for tc in range(100, T - 100, 100):
    sl = slice(tc - 60, tc + 60)
    for i in range(2, nb - 2 - D, 3):
        for j in range(2, nb - 2 - D, 3):
            if not (valid[sl, i, j].mean() > 0.9 and valid[sl, i, j + D].mean() > 0.9 and valid[sl, i + D, j].mean() > 0.9): continue
            lx, cx = xcorr_lag(xb[sl, i, j], xb[sl, i, j + D]); ly, cy = xcorr_lag(xb[sl, i, j], xb[sl, i + D, j])
            if min(cx, cy) < 0.5 or np.hypot(lx, ly) < 1e-3: continue
            u = np.array([lx, ly]) / np.hypot(lx, ly); r = {"t": tc, "i": i, "j": j}
            for W in [1, 3, 5, 7]:
                vx, vy = s[f"dir_x_W{W}"][sl, i, j].astype(np.float32), s[f"dir_y_W{W}"][sl, i, j].astype(np.float32); ok = np.isfinite(vx) & np.isfinite(vy) & (np.hypot(vx, vy) > 0.5)
                if ok.sum() < 20: r[f"cos_W{W}"] = np.nan; continue
                m_ = np.array([vx[ok].mean(), vy[ok].mean()]); r[f"cos_W{W}"] = float(u @ m_ / (np.hypot(*m_) + 1e-12))
            rows.append(r)
df = pd.DataFrame(rows); df.to_csv(R / "dir_check.csv", index=False)
res = {f"W{W}": {"median_cos": float(df[f"cos_W{W}"].median()), "frac_cos_gt_0.9": float((df[f"cos_W{W}"] > 0.9).mean()), "frac_cos_lt_0": float((df[f"cos_W{W}"] < 0).mean())} for W in [1, 3, 5, 7]}
dump_json({"n": len(df), **res}, R / "dir_check.json"); print(len(df), {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in res.items()})
