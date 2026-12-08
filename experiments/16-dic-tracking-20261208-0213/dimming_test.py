"""Step 1b of exp 16: does the DIC dimming hurt detection?

(1) Temporal noise: sigma_t = robust std of (frame t - frame t+1) / sqrt(2) (cells move << 1 px per frame, so this
    is mostly camera + photon noise), relative to the background level, over the movie.
(2) Simulated dimming: take early frames (5-25% of the movie), scale them to the late brightness (k = late/early
    background) and add Gaussian noise so that the relative temporal noise matches the measured late value
    (if late noise is relatively lower, nothing is added). Detect with exp 14's detector on original and dimmed
    stacks and report the fraction of detections recovered within 1 px, and the SNR change.
usage: dimming_test.py MOVIE_DIC
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "14-brightfield-detection-20261207-0225"))
from brightfield_detect import BFParams, detect_frame_multiscale
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir

m = sys.argv[1]; out = run_dir(HERE, f"dimming_test-{m}")
mv = load_movie(m); T = mv.shape[0]
P = BFParams(radii=(2.0, 2.5, 3.0, 3.5, 4.0), k_snr=2.5, k_dark=1.5, t_avg=1)
def rs(x): return 1.4826 * np.median(np.abs(x - np.median(x)))
rows = []
for f in range(0, T - 1, 20):
    a = np.asarray(mv[f]).astype(np.float32); b = np.asarray(mv[f + 1]).astype(np.float32)
    bg = np.percentile(a, 80); st = rs((a - b)[::2, ::2]) / np.sqrt(2)
    rows.append({"FRAME": f, "background": float(bg), "sigma_t": float(st), "rel_sigma_t": float(st / bg)})
nz = pd.DataFrame(rows); nz.to_csv(out / "temporal_noise.csv", index=False)
early = nz[(nz.FRAME > .05 * T) & (nz.FRAME < .25 * T)]; late = nz[nz.FRAME > .85 * T]
k = late.background.median() / early.background.median()
rel_e, rel_l = early.rel_sigma_t.median(), late.rel_sigma_t.median()
rng = np.random.default_rng(0); res = []
for f in np.linspace(.05 * T, .25 * T, 6).astype(int):
    st = np.asarray(mv[f - 1:f + 2]).astype(np.float32)
    bg = np.percentile(st[1], 80); s_e = rel_e * bg
    add = np.sqrt(max((rel_l * k * bg) ** 2 - (k * s_e) ** 2, 0.0))   # extra noise so relative noise matches late frames
    dim = k * st + rng.normal(0, add, st.shape).astype(np.float32) if add > 0 else k * st
    d0 = detect_frame_multiscale(st, f, P); d1 = detect_frame_multiscale(dim, f, P)
    dist, j = cKDTree(d1[["POSITION_X", "POSITION_Y"]].to_numpy()).query(d0[["POSITION_X", "POSITION_Y"]].to_numpy())
    ok = dist <= 1.0
    res.append({"FRAME": int(f), "n_orig": len(d0), "n_dimmed": len(d1), "recovered_within_1px": float(ok.mean()),
                "median_shift_px": float(np.median(dist[ok])), "snr_ratio_median": float(np.median(d1.SNR.to_numpy()[j[ok]] / d0.SNR.to_numpy()[ok])),
                "added_noise_sigma": float(add)})
r = pd.DataFrame(res); r.to_csv(out / "dimming_sim.csv", index=False)
summ = {"provenance": provenance(), "movie": m, "k_late_over_early_background": float(k), "rel_sigma_t_early": float(rel_e), "rel_sigma_t_late": float(rel_l),
        "sim": r.mean(numeric_only=True).to_dict()}
dump_json(summ, out / "summary.json"); print({x: y for x, y in summ.items() if x != "provenance"}); print(r.round(4).to_string())
