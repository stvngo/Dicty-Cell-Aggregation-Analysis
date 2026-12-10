"""Noise-corrected (W = 7) wave speed over time + per-window summary (exp 19). The speed panel of coherence_vs_time.png
uses the uncorrected per-patch speed, biased ~2x low (see speed_refine.py). usage: speed_time.py RUN_DIR MOVIE"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
R = Path(sys.argv[1]); m = sys.argv[2]
sp = np.load(R / "speed_refined.npz")["speed_W7"]; met = pd.read_csv(R / "coherence.csv"); T = sp.shape[0]
med = np.array([np.nanmedian(sp[f]) if np.isfinite(sp[f]).any() else np.nan for f in range(T)])
q25 = np.array([np.nanpercentile(sp[f], 25) if np.isfinite(sp[f]).any() else np.nan for f in range(T)]); q75 = np.array([np.nanpercentile(sp[f], 75) if np.isfinite(sp[f]).any() else np.nan for f in range(T)])
fig, ax = plt.subplots(figsize=(10, 3.6), dpi=100); s = lambda a: pd.Series(a).rolling(25, center=True, min_periods=5).median()
ax.fill_between(range(T), s(q25), s(q75), alpha=.25); ax.plot(range(T), s(med), label="median (W = 7, noise-corrected)"); ax.set_ylim(0, np.nanpercentile(q75, 98) * 1.2)
ax.set_xlabel("frame"); ax.set_ylabel("wave speed (um/min)"); ax2 = ax.twinx(); ax2.plot(met.FRAME, met.period_med_min.rolling(25, center=True, min_periods=5).median(), color="C1", lw=.8); ax2.set_ylabel("median period (min)", color="C1")
ax.legend(fontsize=8, loc="upper left"); ax.set_title(f"{m}: local cAMP wave speed (band = interquartile range across the field)", fontsize=9); fig.tight_layout(); fig.savefig(R / "speed_vs_time_W7.png"); plt.close(fig)
rows = []
for lo in range(0, T, 500):
    w = slice(lo, min(lo + 500, T)); x = sp[w]; mt = met.iloc[lo:lo + 500]
    rows.append({"frames": f"{lo}-{min(lo + 500, T)}", "speed_med_um_min": round(float(np.nanmedian(x)), 1) if np.isfinite(x).any() else None, "period_med_min": round(float(mt.period_med_min.median()), 2),
                 "osc_area": round(float(mt.osc_area_frac.mean()), 2), "defects_per_1000": round(float(mt.defects_per_1000_patches.mean()), 1), "dir_coherence": round(float(mt.dir_coherence.mean()), 2),
                 "kuramoto_local": round(float(mt.kuramoto_local.mean()), 2)})
df = pd.DataFrame(rows); df.to_csv(R / "windows.csv", index=False); print(m); print(df.to_string(index=False))
