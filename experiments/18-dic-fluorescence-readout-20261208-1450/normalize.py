"""Step 3 of exp 18 (usage adds optional smooth=N): per-cell normalisation, dark / light calls and validation.
Joins readout.parquet (per detection) with tracklets of an exp 17 linking run (one-in/one-out chains).
For tracklets lasting >= MIN_LEN frames with median S >= MIN_SNR x NOISE: baseline F0 = running median of S over
+-HALF frames along the tracklet; R = S / F0; dark (Flamindo2 dim = intracellular cAMP high) when
R < 1 - K x (NOISE / F0) and R < 1 - MIN_DROP. Validation: (a) dominant oscillation period from the autocorrelation of
R on tracklets >= 200 frames; (b) maps of R next to the raw fluorescence (do dark cells form travelling bands?);
(c) fraction dark vs time; (d) example traces. usage: normalize.py MOVIE EXP17_RUN_DIR"""
import glob, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "16-dic-tracking-20261208-0213"))
from tracklets import tracklets
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
MIN_LEN, MIN_SNR, HALF, K, MIN_DROP = 60, 3.0, 60, 3.0, 0.15
SMOOTH = int(dict(a.split('=') for a in sys.argv[3:]).get('smooth', 1))   # frames, centred running mean of R along the tracklet (v1 = 1)


def acf_period(x, lo=8, hi=120):
    x = x - ndi.uniform_filter1d(x, 41); x = x - x.mean()
    if x.std() == 0: return np.nan, np.nan
    ac = np.correlate(x, x, "full")[len(x) - 1:]; ac = ac / ac[0]
    seg = ac[lo:hi]; k = int(np.argmax(seg)) + lo
    return (float(k), float(ac[k])) if 0 < k < hi - 1 and ac[k] > 0.1 else (np.nan, float(ac[k]))


def main():
    m, R17 = sys.argv[1], Path(sys.argv[2]); out = run_dir(HERE, f"normalize-{m}" + (f"-smooth{SMOOTH}" if SMOOTH > 1 else ""))
    rd = pd.read_parquet(sorted(glob.glob(str(HERE / f"runs/*-readout-{m}")))[-1] + "/readout.parquet")
    cells = pd.read_parquet(R17 / "cells.parquet", columns=["ID", "FRAME", "POSITION_X", "POSITION_Y"]); ce = pd.read_parquet(R17 / "cell_edges.parquet")
    st = tracklets(cells, ce).merge(rd[["ID", "S", "BG", "NOISE"]], on="ID")
    g = st.groupby("TL"); dur = g.FRAME.transform(lambda f: f.max() - f.min() + 1); snr = g.S.transform("median") / g.NOISE.transform("median")
    s = st[(dur >= MIN_LEN) & (snr >= MIN_SNR)].sort_values(["TL", "FRAME"]).copy()
    s["F0"] = s.groupby("TL").S.transform(lambda v: v.rolling(2 * HALF + 1, center=True, min_periods=20).median())
    s["R"] = s.S / s.F0
    if SMOOTH > 1:   # single-frame readouts are noisy (R swings +-1); average over SMOOTH frames (75 s for 5) << half-period (~3 min)
        s["R"] = s.groupby("TL").R.transform(lambda v: v.rolling(SMOOTH, center=True, min_periods=1).mean())
    s["DARK"] = (s.R < 1 - K * s.NOISE / s.F0 / np.sqrt(SMOOTH)) & (s.R < 1 - MIN_DROP)
    s.to_parquet(out / "normalized.parquet")
    T = load_movie(m).shape[0]
    # (a) periods
    per = []
    for tl, gg in s.groupby("TL"):
        if len(gg) >= 200 and gg.FRAME.diff().max() == 1:
            p, a = acf_period(gg.R.to_numpy()); per.append({"TL": tl, "f0": int(gg.FRAME.min()), "period_frames": p, "acf_peak": a})
    per = pd.DataFrame(per); per.to_csv(out / "periods.csv", index=False)
    # (c) fraction dark vs time and (d) traces
    fd = s.groupby("FRAME").DARK.mean()
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), dpi=100)
    ax[0].plot(fd.index, fd.values, lw=.6); ax[0].set_ylabel("fraction of cells dark"); ax[0].set_xlabel("frame"); ax[0].set_title(f"{m}: cells with fluorescence below baseline (cAMP high)", fontsize=9)
    if len(per.dropna()):
        ax[1].hist(per.period_frames.dropna() * 15 / 60, bins=np.arange(2, 31, 0.5)); ax[1].set_xlabel("dominant period (min)")
        ax[1].set_ylabel("tracklets"); ax[1].set_title(f"autocorrelation period of R (tracklets >= 200 frames; {per.period_frames.notna().sum()} of {len(per)} periodic)", fontsize=9)
    longest = s.groupby("TL").size().sort_values().index[-5:]
    for tl in longest:
        gg = s[s.TL == tl]; ax[2].plot(gg.FRAME, gg.R, lw=.6)
    ax[2].axhline(1, color="k", lw=.5); ax[2].set_xlabel("frame"); ax[2].set_ylabel("R = S / baseline"); ax[2].set_title("five longest tracklets", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "validation.png"); plt.close(fig)
    # (b) maps at frames with the most and the least dark cells among the busy part of the movie
    F = load_movie(m); busy = fd[s.groupby("FRAME").size().reindex(fd.index) > 200]
    picks = [int(busy.idxmax()), int(busy.idxmax()) + 8, int(busy.idxmin())] if len(busy) else []
    for f in picks:
        a = ndi.gaussian_filter(np.asarray(F[f]).astype(np.float32), 1.0); c = s[s.FRAME == f]
        fig, ax = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
        ax[0].imshow(a, cmap="gray", vmin=np.percentile(a, 1), vmax=np.percentile(a, 99.7)); ax[0].set_title(f"{m} raw fluorescence frame {f} (smoothed 1 px)", fontsize=9)
        ax[1].imshow(a, cmap="gray", vmin=np.percentile(a, 1), vmax=np.percentile(a, 99.7), alpha=.35)
        sc = ax[1].scatter(c.POSITION_X, c.POSITION_Y, c=np.clip(c.R, 0.4, 1.6), cmap="RdBu", s=6, vmin=0.4, vmax=1.6)
        ax[1].set_title(f"cells coloured by R (red = dark = cAMP high); {c.DARK.mean():.0%} dark", fontsize=9); plt.colorbar(sc, ax=ax[1], fraction=.046)
        for x in ax: x.set_xticks([]); x.set_yticks([])
        fig.tight_layout(); fig.savefig(out / f"map_f{f}.png"); plt.close(fig)
    res = {"provenance": provenance(), "movie": m, "exp17_run": str(R17), "params": {"MIN_LEN": MIN_LEN, "MIN_SNR": MIN_SNR, "HALF": HALF, "K": K, "MIN_DROP": MIN_DROP, "SMOOTH": SMOOTH},
           "frac_dark_quiet_frames_0_250": float(s[s.FRAME < 250].DARK.mean()), "frac_dark_osc_amplitude_p95_minus_p5": float(np.percentile(fd, 95) - np.percentile(fd, 5)),
           "detections_used": len(s), "frac_of_all_detections": len(s) / len(rd), "tracklets_used": int(s.TL.nunique()), "frac_dark": float(s.DARK.mean()),
           "periodic_tracklets": int(per.period_frames.notna().sum()) if len(per) else 0, "long_tracklets": len(per),
           "period_min_median": float(per.period_frames.median() * 15 / 60) if len(per) and per.period_frames.notna().any() else None, "map_frames": picks}
    dump_json(res, out / "summary.json"); print({k: v for k, v in res.items() if k != "provenance"})


if __name__ == "__main__":
    main()
