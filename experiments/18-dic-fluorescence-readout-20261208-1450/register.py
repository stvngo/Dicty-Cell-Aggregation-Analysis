"""Step 1 of exp 18: are the raw fluorescence movie and the DIC movie aligned in space and time?
Space: phase correlation between the fluorescence (10-frame mean, background-subtracted) and the DIC darkness map
(exp 14's `darkness`, 10-frame mean) at 8 times; cells are bright in fluorescence and dark in DIC, so the peak should be
positive at zero shift if aligned. Time: correlation of the two images at frame lags -20..20 (cells move ~0.1-0.4
px / frame, so only a coarse check). Also the fraction of DIC detections (exp 16) whose fluorescence disk signal is
above the frame's background noise, per lag. usage: register.py MOVIE (5_1 | 5_2 | 31_2)"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "14-brightfield-detection-20261207-0225"))
from brightfield_detect import BFParams, darkness
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir


def fl_bgsub(a):
    a = ndi.gaussian_filter(a.astype(np.float32), 1.0); return a - ndi.zoom(ndi.percentile_filter(a[::4, ::4], 20, size=8), 4, order=1)[:512, :512]


def phase_corr(a, b):
    A = np.fft.fft2(a - a.mean()); B = np.fft.fft2(b - b.mean()); R = A * np.conj(B); R /= np.abs(R) + 1e-9
    r = np.real(np.fft.ifft2(R)); k = np.unravel_index(np.argmax(r), r.shape); s = [(k[i] + 256) % 512 - 256 for i in range(2)]
    return s, float(r.max())


m = sys.argv[1]; out = run_dir(HERE, f"register-{m}")
F = load_movie(m); Dm = load_movie(m + "_dic"); T = F.shape[0]; P = BFParams()
rows = []
for f in np.linspace(100, T - 100, 8).astype(int):
    fl = np.mean([fl_bgsub(np.asarray(F[g])) for g in range(f, f + 10)], axis=0)
    dk = np.mean([darkness(np.asarray(Dm[g]).astype(np.float32), P) for g in range(f, f + 10)], axis=0)
    (dy, dx), pk = phase_corr(fl, dk)
    lags = {}
    for lag in [-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20]:
        g = int(np.clip(f + lag, 0, T - 1)); x = fl_bgsub(np.asarray(F[g])).ravel(); y = darkness(np.asarray(Dm[f]).astype(np.float32), P).ravel()
        lags[lag] = float(np.corrcoef(x, y)[0, 1])
    rows.append({"frame": int(f), "shift_dy": int(dy), "shift_dx": int(dx), "phase_corr_peak": pk, **{f"corr_lag{k}": v for k, v in lags.items()}})
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(out / "register.csv", index=False)
dump_json({"provenance": provenance(), "movie": m, "rows": rows}, out / "summary.json")
