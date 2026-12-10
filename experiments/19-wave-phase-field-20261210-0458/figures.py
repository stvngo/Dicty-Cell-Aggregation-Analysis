"""Figures for an exp 19 field run: coherence / speed / period vs time, phase maps (next to the raw fluorescence, with
propagation arrows), the cross-correlation speed check and the per-cell vs patch phase check. usage: figures.py RUN_DIR MOVIE"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dictytrack.io import load_movie
R = Path(sys.argv[1]); m = sys.argv[2]
d = np.load(R / "field.npz"); z, valid, vg = d["z"], d["valid"], d["valid_grad"]; gx, gy = d["grad_x"].astype(np.float32), d["grad_y"].astype(np.float32); B = int(d["block"])
met = pd.read_csv(R / "coherence.csv"); T = len(met)
sm = lambda s: s.rolling(25, center=True, min_periods=5).median()
fig, ax = plt.subplots(4, 1, figsize=(11, 11), dpi=100, sharex=True)
ax[0].plot(met.FRAME, met.osc_area_frac, label="oscillating area (valid phase)"); ax[0].plot(met.FRAME, met.occupied_area_frac, label="area with enough cells", lw=.8)
ax[0].set_ylabel("fraction of field"); ax[0].legend(fontsize=8); ax[0].set_title(f"{m}: where the wave is measurable", fontsize=9)
ax[1].plot(met.FRAME, sm(met.kuramoto_global), label="global synchrony |<exp(i phi)>|"); ax[1].plot(met.FRAME, sm(met.kuramoto_local), label="local synchrony (3x3 patches)")
ax[1].plot(met.FRAME, sm(met.dir_coherence), label="direction coherence"); ax[1].set_ylim(0, 1); ax[1].legend(fontsize=8); ax[1].set_ylabel("0-1")
a2 = ax[2]; a2.plot(met.FRAME, sm(met.defects_per_1000_patches), color="C3"); a2.set_ylabel("phase singularities\nper 1000 valid patches", color="C3")
ax[3].plot(met.FRAME, sm(met.speed_med_um_min), label="median wave speed (um/min)"); ax3 = ax[3].twinx(); ax3.plot(met.FRAME, sm(met.period_med_min), color="C1", lw=.8); ax3.set_ylabel("median period (min)", color="C1")
ax[3].set_ylabel("speed (um/min)"); ax[3].set_xlabel("frame"); ax[3].legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(R / "coherence_vs_time.png"); plt.close(fig)
# phase maps: frames with high oscillating area, spread over the movie
good = met[met.osc_area_frac > 0.3].FRAME.to_numpy()
picks = list(good[np.linspace(0, len(good) - 1, 4).astype(int)]) if len(good) >= 4 else [T // 5, 2 * T // 5, 3 * T // 5, 4 * T // 5]
F = load_movie(m); nb = z.shape[1]
fig, ax = plt.subplots(2, 4, figsize=(20, 10.5), dpi=90)
for c, f in enumerate(picks):
    a = ndi.gaussian_filter(np.asarray(F[f]).astype(np.float32), 1.5); ax[0, c].imshow(a, cmap="gray", vmin=np.percentile(a, 1), vmax=np.percentile(a, 99.5))
    ax[0, c].set_title(f"{m} raw fluorescence frame {f}", fontsize=9)
    phm = np.where(valid[f], np.angle(z[f]), np.nan)
    ax[1, c].imshow(np.full((nb, nb), 0.5), cmap="gray", vmin=0, vmax=1, extent=(0, 512, 512, 0))
    im = ax[1, c].imshow(phm, cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi, extent=(0, 512, 512, 0))
    k = np.hypot(gx[f], gy[f]); u, v = -gx[f] / np.maximum(k, 1e-9), -gy[f] / np.maximum(k, 1e-9); sel = vg[f]
    yy, xx = np.mgrid[0:nb, 0:nb]; s = sel & (yy % 4 == 2) & (xx % 4 == 2)
    ax[1, c].quiver((xx[s] + .5) * B, (yy[s] + .5) * B, u[s], -v[s], color="k", scale=25, width=.004)
    ax[1, c].set_title(f"phase (0 = cAMP peak), arrows = propagation; grey = no data", fontsize=8)
    for a_ in ax[:, c]: a_.set_xticks([]); a_.set_yticks([])
plt.colorbar(im, ax=ax[1, -1], fraction=.046, label="phase (rad)")
fig.tight_layout(); fig.savefig(R / "phase_maps.png"); plt.close(fig)
chk = pd.read_csv(R / "speed_check.csv"); cc = pd.read_parquet(R / "cell_vs_patch_phase.parquet")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), dpi=100)
if len(chk):
    ax[0].scatter(chk.xcorr_speed, chk.phase_speed, s=4, alpha=.3); lim = [0, np.nanpercentile(np.r_[chk.xcorr_speed, chk.phase_speed], 97)]
    ax[0].plot(lim, lim, "k--", lw=.8); ax[0].set_xlim(lim); ax[0].set_ylim(lim); ax[0].set_xlabel("speed from cross-correlation lags (um/min)"); ax[0].set_ylabel("speed from phase gradient (um/min)")
    ax[0].set_title(f"two speed estimates (n = {len(chk)})", fontsize=9)
    ax[1].hist(chk.cos_dir.dropna(), bins=np.linspace(-1, 1, 41)); ax[1].set_xlabel("cos(angle) between the two direction estimates"); ax[1].set_title("direction agreement", fontsize=9)
if len(cc):
    ax[2].hist(np.degrees(cc.dphi), bins=np.linspace(-180, 180, 73)); ax[2].set_xlabel("cell phase - patch phase (deg)"); ax[2].set_title(f"per-cell vs patch phase ({cc.TL.nunique()} tracklets)", fontsize=9)
fig.tight_layout(); fig.savefig(R / "checks.png"); plt.close(fig)
print(R, picks)
