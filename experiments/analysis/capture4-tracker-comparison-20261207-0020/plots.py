"""Make every figure in figures/ from the tables written by compute.py, and write data/key_numbers.json.

Usage:  ../../.venv/bin/python plots.py
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm

from compute import COS_EDGES, DATA, DT_LONG, EXTREME, N_FRAMES, SEC_PER_FRAME, TBIN
from registry import DEFAULT, HERE, REGISTRY

FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
EPISODE = (750, 1600)
MIN_N = 30                      # bins with fewer non-zero velocity samples are not drawn
ISO_EXTREME = np.arccos(EXTREME) / np.pi          # isotropic P(cos < -0.95) = P(cos > 0.95) = 0.1011
FIT_SHORT = (2, 10)            # frames
FIT_LONG = (50, 250)           # frames (above the 51-frame time-convolution window)
MIN_CHAINS = 50                # track-relative MSD: lags averaged over fewer tracklets are not drawn
MIN_CHAINS_WIN = 20            # time-averaged windowed MSD (pairs from >= 20 distinct tracklets)
MODES = {"edge": "per edge (consecutive linked spots)", "dt5": f"Δt = {DT_LONG} frames along linear tracklets"}
WIN_LABEL = {"0-700": "frames 0–700 (pre-aggregation)", "750-1600": "frames 750–1600 (chemotactic episode)",
             "1600-4000": "frames 1600–4000 (late aggregates)", "all": "all frames"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 110, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.edgecolor": "#888888", "legend.frameon": False, "legend.fontsize": 8,
    "lines.linewidth": 1.5, "figure.facecolor": "white",
})
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("blue_gray_red", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1e"])


SHORT = {"trackmate": "TrackMate", "replica": "TM replica", "A": "A (LoG)", "B": "B (hybrid)",
         "2L300_cells": "2L cells A300", "2L300_clusters": "2L clusters≥300", "2L1000_clusters": "2L clusters≥1000",
         "2L1000_cells": "2L cells A1000"}


def spec(k):
    return REGISTRY[k]


def hatch_missing(ax):
    """masked (too few samples) cells show this hatched background instead of a data colour."""
    ax.set_facecolor("#ffffff")
    ax.patch.set_hatch("////"); ax.patch.set_edgecolor("#bbbbbb")


def frames_to_min(f):
    return np.asarray(f) * SEC_PER_FRAME / 60


def shade_episode(ax, label=False):
    ax.axvspan(*EPISODE, color="#f2a600", alpha=0.10, lw=0, label="chemotactic episode 750–1600" if label else None)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name, f"{(FIG / name).stat().st_size / 1e3:.0f} kB")


def bins(k, mode):
    b = pd.read_csv(DATA / k / f"cosine_bins_{mode}.csv")
    b["tc"] = b.bin + TBIN / 2
    return b


def iso_fraction():
    return (np.arccos(COS_EDGES[:-1]) - np.arccos(COS_EDGES[1:])) / np.pi


KEY: dict = {}


def wmean(b, a, z):
    """sample-weighted mean cosine over all bins starting in [a, z) (all samples, not only bins >= MIN_N)."""
    m = (b.bin >= a) & (b.bin < z) & (b.n_cos > 0)
    return round(float(np.average(b.mean_cos[m], weights=b.n_cos[m])), 3) if m.any() else None


# ----------------------------------------------------------------------------------------- 1 mean cosine vs time
def fig_mean_cosine():
    fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1.6]})
    KEY["mean_cosine"] = {}
    for k in DEFAULT:
        s = spec(k)
        for ax, mode in zip(axs[:2], MODES):
            b = bins(k, mode); ok = b.n_cos >= MIN_N
            y = b.mean_cos.where(ok)
            ax.plot(b.tc, y, color=s.color, ls=s.ls, label=s.label, lw=1.3)
            if s.level == "cluster":
                ax.fill_between(b.tc, y - 2 * b.sem_cos, y + 2 * b.sem_cos, color=s.color, alpha=0.12, lw=0)
            bb = b[ok]; i = bb.mean_cos.idxmin()
            KEY["mean_cosine"].setdefault(k, {})[mode] = {
                "min_mean_cos": round(float(bb.mean_cos[i]), 3), "min_bin_start_frame": int(bb.bin[i]),
                "n_in_min_bin": int(bb.n_cos[i]),
                "mean_cos_0_700": wmean(b, 0, 700), "mean_cos_750_1600": wmean(b, 750, 1600),
                "mean_cos_1600_4000": wmean(b, 1600, 4000),
                "median_samples_per_bin": int(b.n_cos.median())}
        b = bins(k, "dt5").set_index("bin").reindex(range(0, N_FRAMES, TBIN))
        axs[2].plot(b.index + TBIN / 2, b.n_cos, color=s.color, ls=s.ls, lw=1.2)
    for ax, mode in zip(axs[:2], MODES):
        shade_episode(ax, label=(mode == "edge"))
        ax.axhline(0, color="#444444", lw=0.7)
        ax.set_ylabel("mean cos(v, wave)")
        ax.set_ylim(-0.9, 0.5)
        ax.set_title(f"{MODES[mode]}", loc="left")
        ax.text(0.995, 0.03, "cos = −1: toward the top-right cAMP source (chemotaxis)", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="#444444")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=4, loc="upper left", bbox_to_anchor=(0.01, 0.985), fontsize=8)
    axs[2].set_yscale("log"); axs[2].set_ylabel(f"samples / bin\n(Δt = {DT_LONG}, non-zero)")
    axs[2].set_xlabel(f"movie frame (forward time; 1 frame = 15 s, 4000 frames = 1000 min; {TBIN}-frame bins = "
                      f"{TBIN * SEC_PER_FRAME / 60:.1f} min)")
    axs[2].set_xlim(0, N_FRAMES)
    fig.suptitle("Every tracker sees the same chemotactic dip (frames ~750–1600); cluster-level objects dip deeper "
                 "than cells,\nand no tracker shows an early bias toward −1", x=0.01, ha="left", fontsize=11, y=1.05)
    fig.text(0.01, -0.01, f"Mean over velocity samples in {TBIN}-frame bins; zero-length displacements excluded; bins with < {MIN_N} "
             "samples not drawn; bands = ±2 SEM (cluster-level trackers only; SEM ignores within-track correlation).",
             fontsize=7.5, color="#555555")
    fig.tight_layout()
    save(fig, "01_mean_cosine_vs_time.png")


# ----------------------------------------------------------------------------------------- 2 early extremes
def fig_extremes():
    ks = DEFAULT
    fig, axs = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True, sharey=True)
    for ax, k in zip(axs.flat, ks):
        s = spec(k)
        for mode, ls, lw in [("dt5", "-", 1.4), ("edge", ":", 1.2)]:
            b = bins(k, mode); ok = b.n_cos >= MIN_N
            ax.plot(b.tc, b.p_cos_lt_m095.where(ok), color="#1b64be", ls=ls, lw=lw)
            ax.plot(b.tc, b.p_cos_gt_095.where(ok), color="#ec4647", ls=ls, lw=lw)
        ax.axhline(ISO_EXTREME, color="#444444", lw=0.8, ls="--")
        shade_episode(ax)
        ax.set_title(s.label, color="#191919", fontsize=9)
        ax.plot([], [], color=s.color, lw=6, alpha=0.9)  # identity swatch not needed in legend
    ax = axs.flat[-1]
    ax.axis("off")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#1b64be", label="P(cos < −0.95): toward source"),
         Line2D([], [], color="#ec4647", label="P(cos > +0.95): with the wave (away)"),
         Line2D([], [], color="#444444", ls="--", label=f"isotropic expectation {ISO_EXTREME:.3f}"),
         Line2D([], [], color="#777777", ls="-", label=f"Δt = {DT_LONG} frames"),
         Line2D([], [], color="#777777", ls=":", label="per edge")]
    ax.legend(handles=h, loc="upper left", fontsize=8, bbox_to_anchor=(0, 1.02))
    tab = []
    for k in ks:
        sm = json.loads((DATA / k / "summary.json").read_text())
        e = sm["dt5"]["early_0_300"]
        tab.append((SHORT[k], e["p_cos_lt_m095"], e["p_cos_gt_095"], e["n_nonzero"]))
    txt = ("frames 0–300, Δt = 5\n" + f"{'':16s} {'P(<−.95)':>8s} {'P(>.95)':>7s} {'n':>7s}\n" +
           "\n".join(f"{n:<16s} {a:8.3f} {b:7.3f} {m:7d}" for n, a, b, m in tab))
    ax.text(0.0, 0.0, txt, family="monospace", fontsize=7, transform=ax.transAxes, va="bottom")
    for a in axs[-1]:
        a.set_xlabel("movie frame")
    for a in axs[:, 0]:
        a.set_ylabel("fraction of samples")
    axs[0, 0].set_xlim(0, N_FRAMES); axs[0, 0].set_ylim(0, 0.5)
    fig.suptitle("No early excess at cos ≈ −1: before frame ~750 both extremes sit at the isotropic 0.101 for every "
                 "tracker with enough samples;\nthe −1 excess (up to 0.23 for cells, 0.31–0.42 for clusters) appears "
                 "only in the chemotactic episode", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "02_extreme_cosine_fractions.png")


# ----------------------------------------------------------------------------------------- 3/4/5 distributions
def colnorm(H):
    """per-time-bin probability density over cosine (each column integrates to 1)."""
    n = H.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        D = H / n / np.diff(COS_EDGES)[None, :]
    D[(n[:, 0] < MIN_N)] = np.nan
    return D, n[:, 0]


def fig_hist2d():
    ks = DEFAULT
    fig, axs = plt.subplots(len(ks), 2, figsize=(11, 2.0 * len(ks) + 0.8), sharex=True, sharey=True)
    t_edges = np.arange(0, N_FRAMES + TBIN, TBIN)
    for r, k in enumerate(ks):
        for c, mode in enumerate(MODES):
            D, n = colnorm(np.load(DATA / k / f"hist2d_{mode}.npy"))
            ax = axs[r, c]
            D = np.where(np.isfinite(D), np.maximum(D, 0.1), np.nan)    # empty bins -> bottom of the scale
            im = ax.pcolormesh(t_edges, COS_EDGES, np.ma.masked_invalid(D.T), cmap=SEQ, shading="flat", rasterized=True,
                               norm=LogNorm(0.1, 4))
            ax.grid(False); hatch_missing(ax)
            ax.set_yticks([-1, 0, 1])
            if c == 0:
                ax.set_ylabel(f"{spec(k).label}\ncos", fontsize=8)
            if r == 0:
                ax.set_title(MODES[mode])
    for ax in axs[-1]:
        ax.set_xlabel("movie frame")
    fig.subplots_adjust(top=0.93, right=0.86)
    cb = fig.colorbar(im, cax=fig.add_axes([0.88, 0.35, 0.015, 0.3]), extend="both")
    cb.set_label("probability density over cos within each 50-frame column (log colour scale)\n"
                 "isotropic: 0.32 at cos = 0, 2.0 in the outermost bins")
    fig.suptitle("Column-normalised cos × time histograms: the arcsine edges (±1) are present at all times;\n"
                 "the −1 edge strengthens only during frames ~750–1600 (hatched = < 30 samples in the column)",
                 x=0.01, ha="left", fontsize=11, y=0.995)
    save(fig, "03_cos_time_hist2d_colnorm.png")


def fig_ratio():
    ks = DEFAULT
    fig, axs = plt.subplots(len(ks), 1, figsize=(10, 1.55 * len(ks) + 1), sharex=True)
    t_edges = np.arange(0, N_FRAMES + TBIN, TBIN)
    iso = iso_fraction()
    for ax, k in zip(axs, ks):
        H = np.load(DATA / k / f"hist2d_dt5.npy")
        n = H.sum(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            R = np.log2(np.maximum(H, 0.5) / n / iso[None, :])      # empty bins -> 0.5 counts (finite, deep blue)
        R[n[:, 0] < MIN_N] = np.nan
        im = ax.pcolormesh(t_edges, COS_EDGES, np.ma.masked_invalid(R.T), cmap=DIV, norm=TwoSlopeNorm(0, -1.5, 1.5), shading="flat",
                           rasterized=True)
        ax.grid(False); hatch_missing(ax); ax.set_yticks([-1, 0, 1]); ax.set_ylabel("cos")
        ax.set_title(spec(k).label, loc="left", fontsize=9, pad=2)
    axs[-1].set_xlabel("movie frame")
    fig.subplots_adjust(top=0.92, right=0.86)
    cb = fig.colorbar(im, cax=fig.add_axes([0.88, 0.35, 0.015, 0.3]), extend="both")
    cb.set_label("log₂(observed / isotropic) per cos bin\nred = excess, blue = deficit")
    fig.suptitle(f"Departure from an isotropic direction distribution (Δt = {DT_LONG} frames): excess toward the source "
                 "(cos → −1)\nin frames ~750–1600 for every tracker; early frames are isotropic (hatched = < 30 samples)",
                 x=0.01, ha="left", fontsize=11, y=0.995)
    save(fig, "04_cos_time_ratio_to_isotropic.png")


def fig_hist3d():
    """3D surface of observed/isotropic per (time, cos) bin. Built with our own meshgrid (indexing='ij', Z[i, j] =
    value at time i, cos j, no transpose), not analysis/utils.plot_3d_distribution."""
    ks = ["trackmate", "A", "B", "2L300_cells", "2L300_clusters", "2L1000_clusters"]
    fig = plt.figure(figsize=(14, 8.8))
    tb, cb = 2, 2      # 100-frame x 0.1-cos bins
    for p, k in enumerate(ks):
        H = np.load(DATA / k / "hist2d_dt5.npy")
        H = H.reshape(H.shape[0] // tb, tb, -1).sum(1)
        H = H.reshape(H.shape[0], H.shape[1] // cb, cb).sum(2)
        ce = COS_EDGES[::cb]
        iso = (np.arccos(ce[:-1]) - np.arccos(ce[1:])) / np.pi
        n = H.sum(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            Z = (H / n) / iso[None, :]
        Z[n[:, 0] < MIN_N] = np.nan
        tc = np.arange(0, N_FRAMES, TBIN * tb) + TBIN * tb / 2
        T, C = np.meshgrid(tc, (ce[:-1] + ce[1:]) / 2, indexing="ij")
        assert T.shape == Z.shape and np.all(T[:, 0] == tc)
        ax = fig.add_subplot(2, 3, p + 1, projection="3d")
        Zc = np.clip(Z, 0, 3.5)
        ax.plot_surface(T, C, np.nan_to_num(Zc, nan=0), facecolors=DIV(np.clip(np.log2(np.nan_to_num(Zc, nan=1) + 1e-3) / 3 + 0.5, 0, 1)),
                        rstride=1, cstride=1, linewidth=0.2, edgecolor="#55555555", shade=False)
        ax.set_xlabel("movie frame", labelpad=4); ax.set_ylabel("cos(v, wave)", labelpad=4)
        ax.set_zlabel("observed / isotropic", labelpad=4)
        ax.set_title(spec(k).label, fontsize=9.5)
        ax.view_init(elev=30, azim=-125)
        ax.set_zlim(0, 3.5); ax.set_xlim(0, N_FRAMES); ax.set_ylim(-1, 1)
        ax.tick_params(labelsize=7, pad=0)
        if np.isnan(Z).any():
            ax.text2D(0.02, 0.9, "z = 0 where < 30 samples", transform=ax.transAxes, fontsize=7, color="#555555")
    fig.suptitle(f"3D view of the cos × time distribution relative to isotropic (Δt = {DT_LONG}; 100-frame × 0.1 bins; "
                 "1 = isotropic, red > 1, blue < 1).\nA ridge at cos = −1 (toward the source) rises in frames ~800–1600 "
                 "for every tracker; elsewhere the surface is flat at ~1 (clusters: noisy, few samples)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.subplots_adjust(wspace=0.08, hspace=0.12, left=0.0, right=0.97, top=0.9, bottom=0.03)
    save(fig, "05_cos_time_3d_ratio_surface.png")


# ----------------------------------------------------------------------------------------- 6/7 MSD
def fit_alpha(lag, msd, rng):
    m = (lag >= rng[0]) & (lag <= rng[1]) & np.isfinite(msd) & (msd > 0)
    if m.sum() < 3:
        return np.nan
    return float(np.polyfit(np.log(lag[m]), np.log(msd[m]), 1)[0])


def fig_msd_track_relative():
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    KEY["msd_track_relative_alpha"] = {}
    for k in DEFAULT:
        s = spec(k)
        t = pd.read_csv(DATA / k / "msd_track_relative.csv")
        t = t[t["count"] >= MIN_CHAINS]
        lag = t.lag.to_numpy(); msd = t["mean"].to_numpy()
        a1, a2 = fit_alpha(lag, msd, FIT_SHORT), fit_alpha(lag, msd, FIT_LONG)
        KEY["msd_track_relative_alpha"][k] = {"short": round(a1, 2), "long": round(a2, 2)}
        axs[0].loglog(frames_to_min(lag), msd, color=s.color, ls=s.ls, lw=1.3,
                      label=f"{s.label}  α = {a1:.2f} / {a2:.2f}".replace("nan", "n/a"))
        tt = pd.read_csv(DATA / k / "msd_track_relative.csv")
        axs[1].loglog(frames_to_min(tt.lag), tt["count"], color=s.color, ls=s.ls, lw=1.2)
    x = np.array([0.5, 20]); axs[0].loglog(x, 3 * x ** 1, color="#999999", lw=0.8, ls="--")
    axs[0].loglog(x, 3 * x ** 2, color="#999999", lw=0.8, ls="-.")
    axs[0].text(20, 60, "α = 1", color="#777777", fontsize=8); axs[0].text(20, 1200, "α = 2", color="#777777", fontsize=8)
    for r in (FIT_SHORT, FIT_LONG):
        axs[0].axvspan(*frames_to_min(r), color="#efefef", lw=0, zorder=0)
    axs[0].axvline(frames_to_min(51), color="#bbbbbb", lw=0.8, ls=":")
    axs[0].text(frames_to_min(51) * 1.05, 0.9, "51-frame\nsmoothing\nwindow", fontsize=7, color="#777777")
    axs[0].set_xlabel("time since start of linear tracklet (min)"); axs[0].set_ylabel("MSD  ⟨|r(t) − r(start)|²⟩  (µm²)")
    axs[0].set_title(f"Track-relative MSD (edge-features-3 convention), lags with ≥ {MIN_CHAINS} tracklets;\n"
                     f"α fitted over {FIT_SHORT[0]}–{FIT_SHORT[1]} frames / {FIT_LONG[0]}–{FIT_LONG[1]} frames (grey bands)",
                     loc="left", fontsize=9)
    axs[0].legend(fontsize=7.5, loc="upper left")
    axs[1].set_xlabel("time since tracklet start (min)"); axs[1].set_ylabel("tracklets contributing")
    axs[1].set_title("Survivors per lag (long lags = few, long-lived objects)", loc="left", fontsize=9)
    axs[1].axhline(MIN_CHAINS, color="#999999", lw=0.8, ls="--")
    fig.suptitle("Track-relative MSD: cluster-level objects (TrackMate, two-level clusters) are displaced ~3–10× more "
                 "than single cells at the same lag;\nthe three cell-level trackers agree closely. α depends on the "
                 "fit range (short lags inflated by track-start jumps)", x=0.01, ha="left", fontsize=11, y=1.04)
    fig.tight_layout()
    save(fig, "06_msd_track_relative.png")


def fig_msd_windows():
    wins = ["0-700", "750-1600", "1600-4000"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    KEY["msd_time_averaged_alpha"] = {}
    for ax, w in zip(axs, wins):
        for k in DEFAULT:
            s = spec(k)
            m = pd.read_csv(DATA / k / "msd_lag_windows.csv")
            m = m[(m.window == w) & (m.n_chains >= MIN_CHAINS_WIN)]
            lag = m.lag.to_numpy(); msd = m["mean"].to_numpy()
            a1, a2 = fit_alpha(lag, msd, FIT_SHORT), fit_alpha(lag, msd, FIT_LONG)
            KEY["msd_time_averaged_alpha"].setdefault(k, {})[w] = {"short": round(a1, 2), "long": round(a2, 2),
                                                                    "msd_um2_at_lag50": float(np.interp(50, lag, msd)) if len(lag) and lag.max() >= 50 else None}
            ax.loglog(frames_to_min(lag), msd, color=s.color, ls=s.ls, lw=1.3, marker="o", ms=2.5,
                      label=f"{SHORT[k]:<17s} α = {a1:.2f} / {a2:.2f}".replace("nan", "n/a "))
        for r in (FIT_SHORT, FIT_LONG):
            ax.axvspan(*frames_to_min(r), color="#efefef", lw=0, zorder=0)
        x = np.array([0.3, 30]); ax.loglog(x, 2 * x, color="#999999", lw=0.8, ls="--")
        ax.loglog(x, 2 * x ** 2, color="#999999", lw=0.8, ls="-.")
        ax.set_title(WIN_LABEL[w], loc="left")
        ax.set_xlabel("lag τ (min)")
        ax.legend(fontsize=6.8, loc="upper left", prop={"family": "monospace", "size": 6.8})
    axs[0].set_ylabel("time-averaged MSD(τ) (µm²)")
    fig.suptitle("Time-averaged lag MSD by movie phase (both ends inside the window; pairs on the same linear tracklet; "
                 f"lags with ≥ {MIN_CHAINS_WIN} tracklets).\nMotion is fastest and most directed in 750–1600 (long-lag α 1.4–1.8 for all trackers); "
                 "α short/long = fits over 2–10 / 50–250 frames; dashed α = 1, dash-dot α = 2", x=0.01, ha="left",
                 fontsize=10.5, y=1.04)
    fig.tight_layout()
    save(fig, "07_msd_time_windows.png")


# ----------------------------------------------------------------------------------------- 8/9 NN distances
def nn(k, subset):
    d = pd.read_csv(DATA / k / "nn_per_frame.csv")
    return d[d.subset == subset].set_index("frame").reindex(range(N_FRAMES))


def roll(x, w=25):
    return x.rolling(w, center=True, min_periods=w // 2).mean()


def fig_nn_clusters():
    series = [("trackmate", "all", "TrackMate trial_5, all spots (each spot = one 'cluster', as in the notebook)", ":"),
              ("trackmate", "area>=1000", "TrackMate trial_5, spots ≥ 1000 px²", "-"),
              ("B", "area>=1000", "B: threshold-99 objects ≥ 1000 px²", "-"),
              ("2L300_clusters", "all", "two-level clusters ≥ 300 px²", "-"),
              ("2L1000_clusters", "all", "two-level clusters ≥ 1000 px²", "--")]
    fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    KEY["nn_cluster_um"] = {}
    for k, sub, lab, ls in series:
        d = nn(k, sub)
        c = spec(k).color
        axs[0].plot(d.index, roll(d.median_um), color=c, ls=ls, label=lab)
        axs[1].plot(d.index, roll(d.n), color=c, ls=ls)
        KEY["nn_cluster_um"][f"{k}:{sub}"] = {f"median_of_frames_{a}_{b}": round(float(d.median_um.loc[a:b - 1].median()), 1)
                                             for a, b in [(0, 700), (750, 1600), (1600, 4000), (3500, 4000)]}
    axs[0].set_ylabel("nearest-neighbour distance (µm)\nmedian over objects, 25-frame rolling mean")
    axs[0].text(0.995, 0.02, "≥ 1000 px² curves start at frame ~1250: before that, < 2 such objects per frame",
                transform=axs[0].transAxes, ha="right", fontsize=7.5, color="#555555")
    axs[0].set_yscale("log")
    axs[0].legend(fontsize=8, loc="upper left")
    shade_episode(axs[0]); shade_episode(axs[1])
    axs[1].set_yscale("log"); axs[1].set_ylabel("objects / frame"); axs[1].set_xlabel("movie frame")
    axs[1].set_xlim(0, N_FRAMES)
    fig.suptitle("Inter-cluster nearest-neighbour distance depends on what counts as a cluster: all TrackMate spots ~55 µm "
                 "apart before frame 800,\nrising to ~200–400 µm; aggregates ≥ 1000 px² (identical in TrackMate, B and "
                 "two-level) ~300–500 µm, then ~650 µm once 4 remain (frame ≥ 2400)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, "08_nn_inter_cluster_distance.png")


def fig_nn_cells():
    series = [("A", "all", "A: LoG spots (incl. texture dots inside clusters)", "-"),
              ("B", "log_cells", "B: LoG spots outside ≥ 1000 px² objects", "-"),
              ("2L300_cells", "all", "two-level cells (outside ≥ 300 px² clusters)", "-"),
              ("2L1000_cells", "all", "two-level cells (outside ≥ 1000 px² clusters)", "--")]
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    KEY["nn_cell_um"] = {}
    for k, sub, lab, ls in series:
        d = nn(k, sub)
        c = spec(k).color
        axs[0].plot(d.index, roll(d.median_um), color=c, ls=ls, label=lab)
        axs[1].plot(d.index, roll(d.n), color=c, ls=ls)
        KEY["nn_cell_um"][f"{k}:{sub}"] = {f"median_of_frames_{a}_{b}": round(float(d.median_um.loc[a:b - 1].median()), 1)
                                          for a, b in [(0, 700), (750, 1600), (1600, 4000), (3500, 4000)]}
    axs[0].set_ylabel("cell–cell nearest-neighbour distance (µm)\nmedian, 25-frame rolling mean")
    axs[0].legend(fontsize=8, loc="upper left")
    shade_episode(axs[0]); shade_episode(axs[1])
    axs[1].set_ylabel("cell spots / frame"); axs[1].set_xlabel("movie frame"); axs[1].set_xlim(0, N_FRAMES)
    axs[1].set_ylim(bottom=0)
    fig.suptitle("Cell-level nearest-neighbour spacing stays ~30 µm until frame ~2000 although free-cell counts fall 4× "
                 "(cells stream rather than spread);\nlate free cells are 40–140 µm apart. A stays ~28 µm because it "
                 "also places dots on cluster texture (a different quantity from Fig. 08)", x=0.01, ha="left",
                 fontsize=10.5)
    fig.tight_layout()
    save(fig, "09_nn_cell_spacing.png")


# ----------------------------------------------------------------------------------------- 10-13 extras
def fig_counts():
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k in DEFAULT:
        s = spec(k)
        c = pd.read_csv(DATA / k / "counts_per_frame.csv")
        c = c[c.subset == "all"].set_index("frame").n.reindex(range(N_FRAMES))
        ax.plot(c.index, roll(c, 11), color=s.color, ls=s.ls, label=s.label)
    c = pd.read_csv(DATA / "B" / "counts_per_frame.csv"); c = c[c.subset == "area>=1000"].set_index("frame").n.reindex(range(N_FRAMES))
    ax.plot(c.index, roll(c, 11), color=spec("B").color, ls=":", label="B: objects ≥ 1000 px² only")
    shade_episode(ax)
    ax.set_yscale("log"); ax.set_xlabel("movie frame"); ax.set_ylabel("linked objects per frame (11-frame mean)")
    ax.set_xlim(0, N_FRAMES)
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("Cell-level trackers link ~4× more objects than TrackMate early and ~20× late; cluster counts peak in "
                 "the episode\nand the ≥ 1000 px² aggregates coalesce to 4 by frame ~2400", loc="left")
    fig.tight_layout()
    save(fig, "10_objects_per_frame.png")


def fig_speed():
    wins = ["0-700", "750-1600", "1600-4000"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    KEY["median_speed_um_min_dt5_nonzero"] = {}
    for ax, w in zip(axs, wins):
        for k in DEFAULT:
            s = spec(k)
            h = pd.read_csv(DATA / k / "speed_hist_dt5.csv"); h = h[h.window == w]
            if h["count"].sum() < 300:
                continue
            dens = h["count"] / h["count"].sum() / np.log10(h.hi / h.lo)
            ax.plot(np.sqrt(h.lo * h.hi), dens, color=s.color, ls=s.ls, label=s.label)
            cdf = np.cumsum(h["count"]) / h["count"].sum()
            med = float(np.interp(0.5, cdf, h.hi))
            KEY["median_speed_um_min_dt5_nonzero"].setdefault(k, {})[w] = round(med, 2)
        ax.set_xscale("log"); ax.set_title(WIN_LABEL[w], loc="left"); ax.set_xlabel("speed over Δt = 5 frames (µm/min)")
        ax.set_xlim(1e-2, 20)
    axs[0].set_ylabel("density per log₁₀(speed)")
    axs[0].legend(fontsize=7)
    fig.suptitle("Speed distributions (Δt = 5, non-zero; trackers with < 300 samples in a window omitted): in the "
                 "episode cluster centroids are ~2–3× faster than single cells\n(centroid motion includes accretion "
                 "and shape change); in 1600–4000 they overlap (cells peak at ~1 µm/min, clusters broader)", x=0.01, ha="left", fontsize=11, y=1.05)
    fig.tight_layout()
    save(fig, "11_speed_distributions.png")


def fig_stationary():
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    KEY["frac_zero_length_edges"] = {}
    for k in DEFAULT:
        s = spec(k)
        b = bins(k, "edge")
        axs[0].plot(b.tc, 100 * b.frac_zero, color=s.color, ls=s.ls, label=s.label)
        KEY["frac_zero_length_edges"][k] = round(float(b.n_zero.sum() / b.n.sum()), 4)
        b5 = bins(k, "dt5")
        axs[1].plot(b5.tc, b5.median_speed_um_min.where(b5.n >= MIN_N), color=s.color, ls=s.ls)
    axs[0].set_ylabel("zero-length edges (%)"); axs[0].legend(ncol=2, fontsize=7.5)
    axs[1].set_ylabel(f"median speed, Δt = {DT_LONG}\n(µm/min, incl. zeros)"); axs[1].set_xlabel("movie frame")
    axs[1].set_xlim(0, N_FRAMES); axs[1].set_yscale("log")
    from matplotlib.ticker import FuncFormatter
    axs[1].set_yticks([0.2, 0.3, 0.5, 1, 2, 3, 4]); axs[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axs[1].yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    shade_episode(axs[0]); shade_episode(axs[1])
    fig.suptitle("TrackMate polygon centroids are exactly static on 34% of edges (40–50% early, ~15% in the episode, "
                 "30–45% late); LoG sub-pixel\nspots almost never are (< 0.5%). Median speed peaks in frames ~1300–2100 for "
                 "every tracker",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "12_stationary_edges_and_speed.png")


def fig_angles():
    ks = ["trackmate", "A", "B", "2L300_cells"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    wave_ang = np.degrees(np.arctan2(-0.485, -0.875))           # direction of wave travel (math coords)
    for ax, mode in zip(axs, MODES):
        for k in ks:
            s = spec(k)
            h = pd.read_csv(DATA / k / f"angle_hist_{mode}.csv"); h = h[h.window == "0-300"]
            r = h["count"] / h["count"].mean()
            ax.plot(np.degrees((h.lo + h.hi) / 2), r, color=s.color, ls=s.ls, label=s.label, drawstyle="steps-mid")
        ax.axhline(1, color="#444444", lw=0.7)
        for a, t in [(wave_ang, "wave\ntravel"), (wave_ang + 180, "toward\nsource")]:
            ax.axvline(a, color="#999999", ls="--", lw=0.8); ax.text(a + 2, 1.42, t, fontsize=7.5, color="#555555")
        ax.set_xlim(-180, 180); ax.set_xticks(range(-180, 181, 45)); ax.set_ylim(0.6, 1.55)
        ax.set_xlabel("displacement direction (deg, math convention: 0 = right, 90 = up)")
        ax.set_title(f"frames 0–300, {MODES[mode]}", loc="left")
    axs[0].set_ylabel("count / mean count (1 = isotropic)")
    axs[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Early (frames 0–300) displacement directions: per-edge LoG steps prefer the pixel axes (0/±90/180°, "
                 "+20%) and avoid diagonals, and the wave axis\n(−151°/29°) sits near a dip, so per-edge P(|cos| > 0.95) "
                 "is slightly BELOW isotropic; at Δt = 5 all trackers are isotropic to within ~±10%.\nNo direction "
                 "toward the source is preferred: the early ±1 cosine pile-up is the isotropic arcsine shape "
                 "(cluster trackers omitted: too few samples)", x=0.01, ha="left", fontsize=10.5, y=1.08)
    fig.tight_layout()
    save(fig, "13_early_direction_histogram.png")


if __name__ == "__main__":
    fig_mean_cosine(); fig_extremes(); fig_hist2d(); fig_ratio(); fig_hist3d()
    fig_msd_track_relative(); fig_msd_windows(); fig_nn_clusters(); fig_nn_cells()
    fig_counts(); fig_speed(); fig_stationary(); fig_angles()
    KEY["summaries"] = {k: json.loads((DATA / k / "summary.json").read_text()) for k in REGISTRY}
    (DATA / "key_numbers.json").write_text(json.dumps(KEY, indent=1))
    print("wrote data/key_numbers.json")
