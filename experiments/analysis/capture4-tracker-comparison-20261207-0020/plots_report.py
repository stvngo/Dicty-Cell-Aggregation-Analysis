"""Report figures for the Capture 4 tracker comparison (used by report.py; also runnable as a script).

Every function reads only the committed tables in data/ and returns a matplotlib Figure with a short one-line title.
Explanations (what colours, bands and line styles mean) live in the captions of report.py, not in the figures.

This module is self-contained: it does NOT import registry.py or compute.py (those need the raw tracker runs on
rappel), so report.py works with nothing but a copy of this analysis folder. The constants and the tracker
colours below are copies of compute.py / registry.py; `python plots_report.py --check` verifies they still match.

Usage:
    python plots_report.py            # write figures_report/*.png
    python plots_report.py --check    # also cross-check the constants against compute.py / registry.py (rappel only)

The original figures/ (long, finding-style titles, made by plots.py) are left untouched.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIG_DIR = HERE / "figures_report"

# ---- constants (copies of compute.py / plots.py; see --check) ---------------------------------------------------
UM_PER_PX = 3.731309
SEC_PER_FRAME = 15.0
N_FRAMES = 4000
WAVE = (-0.875, -0.485)          # math coordinates (y up), points down-left
DT_LONG = 5                      # frames
TBIN = 50                        # frames per time bin
COS_EDGES = np.linspace(-1, 1, 41)
EXTREME = 0.95
ISO_EXTREME = float(np.arccos(EXTREME) / np.pi)   # isotropic P(cos < -0.95) = P(cos > 0.95) = 0.1011
EPISODE = (750, 1600)
MIN_N = 30                       # bins with fewer non-zero velocity samples are not drawn
FIT_SHORT = (2, 10)              # frames
FIT_LONG = (50, 250)             # frames
MIN_CHAINS = 50                  # track-relative MSD: lags with fewer tracklets are not drawn
MIN_CHAINS_WIN = 20              # windowed MSD: lags with fewer distinct tracklets are not drawn
WINDOWS = ["0-700", "750-1600", "1600-4000"]
WIN_TITLE = {"0-700": "Frames 0–700", "750-1600": "Frames 750–1600 (episode)", "1600-4000": "Frames 1600–4000"}
MODE_TITLE = {"edge": "Per edge", "dt5": f"Δt = {DT_LONG} frames"}
FRAME_LABEL = "movie frame (1 frame = 15 s; 4000 frames = 1000 min)"


@dataclass(frozen=True)
class Tracker:
    key: str
    label: str      # legend label
    short: str      # compact label for tables and panel rows
    color: str
    level: str      # cell | cluster | mixed
    ls: str = "-"
    default: bool = True


# Colours and line styles are those of registry.REGISTRY (fixed per tracker, never by rank).
TRACKERS: dict[str, Tracker] = {t.key: t for t in [
    Tracker("trackmate", "TrackMate trial_5 (reference)", "TrackMate", "#257de0", "cluster"),
    Tracker("replica", "TrackMate replica (exp 02)", "TM replica", "#0e3d7e", "cluster", "--"),
    Tracker("A", "A: LoG + Kalman/gap", "A (LoG)", "#f47230", "cell"),
    Tracker("B", "B: hybrid (≥1000 px² + LoG)", "B (hybrid)", "#00b894", "mixed"),
    Tracker("2L300_cells", "Two-level cells (A300)", "2L cells A300", "#008a17", "cell"),
    Tracker("2L300_clusters", "Two-level clusters ≥300 px²", "2L clusters ≥300", "#ee7fac", "cluster"),
    Tracker("2L1000_clusters", "Two-level clusters ≥1000 px²", "2L clusters ≥1000", "#6a4ce2", "cluster"),
    Tracker("2L1000_cells", "Two-level cells (A1000)", "2L cells A1000", "#ec4647", "cell", default=False),
]}
DEFAULT = [k for k, t in TRACKERS.items() if t.default]

EPISODE_COLOR = "#f2a600"
NEG_COLOR = "#1b64be"     # cos -> -1 (toward the source)
POS_COLOR = "#ec4647"     # cos -> +1 (with the wave)
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("blue_gray_red", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1e"])

STYLE = {
    "figure.dpi": 110, "savefig.dpi": 130, "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "figure.titlesize": 13, "figure.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.edgecolor": "#888888", "legend.frameon": False, "legend.fontsize": 8.5,
    "lines.linewidth": 1.5, "figure.facecolor": "white", "axes.titlelocation": "left",
}
plt.rcParams.update(STYLE)


# ---- data access -------------------------------------------------------------------------------------------------
def bins(data: Path, k: str, mode: str) -> pd.DataFrame:
    b = pd.read_csv(Path(data) / k / f"cosine_bins_{mode}.csv")
    b["tc"] = b.bin + TBIN / 2
    return b


def summary(data: Path, k: str) -> dict:
    return json.loads((Path(data) / k / "summary.json").read_text())


def key_numbers(data: Path) -> dict:
    return json.loads((Path(data) / "key_numbers.json").read_text())


def nn_series(data: Path, k: str, subset: str) -> pd.DataFrame:
    d = pd.read_csv(Path(data) / k / "nn_per_frame.csv")
    return d[d.subset == subset].set_index("frame").reindex(range(N_FRAMES))


def roll(x: pd.Series, w: int = 25) -> pd.Series:
    return x.rolling(w, center=True, min_periods=w // 2).mean()


def frames_to_min(f):
    return np.asarray(f, dtype=float) * SEC_PER_FRAME / 60


def fit_alpha(lag, msd, rng) -> float:
    """log-log least-squares slope over lags in [rng[0], rng[1]] (frames); NaN if < 3 points."""
    lag, msd = np.asarray(lag, float), np.asarray(msd, float)
    m = (lag >= rng[0]) & (lag <= rng[1]) & np.isfinite(msd) & (msd > 0)
    if m.sum() < 3:
        return np.nan
    return float(np.polyfit(np.log(lag[m]), np.log(msd[m]), 1)[0])


# ---- small drawing helpers ---------------------------------------------------------------------------------------
def shade_episode(ax, label: str | None = None):
    ax.axvspan(*EPISODE, color=EPISODE_COLOR, alpha=0.12, lw=0, label=label, zorder=0)


def plain_log_ticks(axis):
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def hatch_missing(ax):
    ax.set_facecolor("#ffffff")
    ax.patch.set_hatch("////")
    ax.patch.set_edgecolor("#c8c8c8")


def _keys(trackers):
    return [k for k in (trackers if trackers is not None else DEFAULT) if k in TRACKERS]


# ---- Fig 1: mean cosine vs time ----------------------------------------------------------------------------------
def fig_mean_cosine(data: Path = DATA, trackers=None, modes=("edge", "dt5"), show_counts: bool = True):
    ks = _keys(trackers)
    modes = list(modes)
    n_rows = len(modes) + int(show_counts)
    ratios = [3] * len(modes) + ([1.5] if show_counts else [])
    fig, axs = plt.subplots(n_rows, 1, figsize=(11, 2.9 * len(modes) + (1.6 if show_counts else 0) + 1.0),
                            sharex=True, gridspec_kw={"height_ratios": ratios}, squeeze=False, layout="constrained")
    axs = axs[:, 0]
    for k in ks:
        t = TRACKERS[k]
        for ax, mode in zip(axs, modes):
            b = bins(data, k, mode)
            ok = b.n_cos >= MIN_N
            y = b.mean_cos.where(ok)
            ax.plot(b.tc, y, color=t.color, ls=t.ls, lw=1.4, label=t.label)
            if t.level == "cluster":
                ax.fill_between(b.tc, y - 2 * b.sem_cos, y + 2 * b.sem_cos, color=t.color, alpha=0.13, lw=0)
        if show_counts:
            b = bins(data, k, "dt5").set_index("bin").reindex(range(0, N_FRAMES, TBIN))
            axs[-1].plot(b.index + TBIN / 2, b.n_cos, color=t.color, ls=t.ls, lw=1.2)
    for ax, mode in zip(axs, modes):
        shade_episode(ax, "chemotactic episode (frames 750–1600)" if ax is axs[0] else None)
        ax.axhline(0, color="#444444", lw=0.7)
        ax.set_ylabel("mean cos θ")
        ax.set_ylim(-0.9, 0.5)
        ax.set_title(MODE_TITLE[mode])
    if show_counts:
        shade_episode(axs[-1])
        axs[-1].set_yscale("log")
        axs[-1].set_ylabel("samples / bin")
        axs[-1].set_title(f"Samples per 50-frame bin (Δt = {DT_LONG})")
        axs[-1].axhline(MIN_N, color="#999999", lw=0.8, ls="--")
    axs[-1].set_xlabel(FRAME_LABEL)
    axs[-1].set_xlim(0, N_FRAMES)
    fig.suptitle("Mean cosine vs time", x=0.01, ha="left")
    axs[0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.1), borderaxespad=0, fontsize=8.5)
    return fig


# ---- Fig 2: extreme cosine fractions ----------------------------------------------------------------------------
def fig_extremes(data: Path = DATA, trackers=None):
    ks = _keys(trackers)
    ncol = 4
    nrow = int(np.ceil((len(ks) + 1) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(13.5, 3.2 * nrow + 0.6), sharex=True, sharey=True, squeeze=False)
    for ax, k in zip(axs.flat, ks):
        for mode, ls, lw in [("dt5", "-", 1.5), ("edge", ":", 1.3)]:
            b = bins(data, k, mode)
            ok = b.n_cos >= MIN_N
            ax.plot(b.tc, b.p_cos_lt_m095.where(ok), color=NEG_COLOR, ls=ls, lw=lw)
            ax.plot(b.tc, b.p_cos_gt_095.where(ok), color=POS_COLOR, ls=ls, lw=lw)
        ax.axhline(ISO_EXTREME, color="#444444", lw=0.9, ls="--")
        shade_episode(ax)
        ax.set_title(TRACKERS[k].label, fontsize=10)
    for ax in list(axs.flat)[len(ks):]:
        ax.axis("off")
    leg_ax = list(axs.flat)[len(ks)]
    h = [Line2D([], [], color=NEG_COLOR, label="P(cos < −0.95)"),
         Line2D([], [], color=POS_COLOR, label="P(cos > +0.95)"),
         Line2D([], [], color="#444444", ls="--", label=f"isotropic value {ISO_EXTREME:.3f}"),
         Line2D([], [], color="#777777", ls="-", label=f"Δt = {DT_LONG} frames"),
         Line2D([], [], color="#777777", ls=":", label="per edge"),
         Patch(color=EPISODE_COLOR, alpha=0.25, label="episode 750–1600")]
    leg_ax.legend(handles=h, loc="center left", fontsize=9.5)
    for ax in axs[-1]:
        ax.set_xlabel("movie frame")
    # the last real axis in each column needs tick labels when the cell below is the legend
    for c in range(ncol):
        col = [axs[r, c] for r in range(nrow) if axs[r, c].axison]
        if col and col[-1] is not axs[-1, c]:
            col[-1].xaxis.set_tick_params(labelbottom=True)
            col[-1].set_xlabel("movie frame")
    for ax in axs[:, 0]:
        ax.set_ylabel("fraction of samples")
    axs[0, 0].set_xlim(0, N_FRAMES)
    axs[0, 0].set_ylim(0, 0.6)
    fig.suptitle("Extreme-cosine fractions vs time", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


# ---- Figs 3-5: cosine distributions -----------------------------------------------------------------------------
def iso_fraction(edges=COS_EDGES):
    return (np.arccos(edges[:-1]) - np.arccos(edges[1:])) / np.pi


def fig_hist2d(data: Path = DATA, trackers=None):
    ks = _keys(trackers)
    fig, axs = plt.subplots(len(ks), 2, figsize=(12, 1.85 * len(ks) + 1.2), sharex=True, sharey=True, squeeze=False)
    t_edges = np.arange(0, N_FRAMES + TBIN, TBIN)
    im = None
    for r, k in enumerate(ks):
        for c, mode in enumerate(["edge", "dt5"]):
            H = np.load(Path(data) / k / f"hist2d_{mode}.npy")
            n = H.sum(1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                D = H / n / np.diff(COS_EDGES)[None, :]
            D[n[:, 0] < MIN_N] = np.nan
            D = np.where(np.isfinite(D), np.maximum(D, 0.1), np.nan)
            ax = axs[r, c]
            im = ax.pcolormesh(t_edges, COS_EDGES, np.ma.masked_invalid(D.T), cmap=SEQ, shading="flat",
                               rasterized=True, norm=LogNorm(0.1, 4))
            ax.grid(False)
            hatch_missing(ax)
            ax.set_yticks([-1, 0, 1])
            if c == 0:
                ax.set_ylabel(f"{TRACKERS[k].short}\ncos θ", fontsize=9)
            if r == 0:
                ax.set_title(MODE_TITLE[mode])
    for ax in axs[-1]:
        ax.set_xlabel(FRAME_LABEL)
    fig.suptitle("Cosine distribution vs time (column-normalised)", x=0.01, ha="left")
    fig.subplots_adjust(top=1 - 0.75 / fig.get_figheight(), right=0.86, hspace=0.18, wspace=0.06)
    cb = fig.colorbar(im, cax=fig.add_axes([0.885, 0.3, 0.015, 0.4]), extend="both")
    cb.set_label("probability density over cos θ (log scale)")
    return fig


def fig_ratio(data: Path = DATA, trackers=None):
    ks = _keys(trackers)
    fig, axs = plt.subplots(len(ks), 1, figsize=(11, 1.5 * len(ks) + 1.3), sharex=True, squeeze=False)
    axs = axs[:, 0]
    t_edges = np.arange(0, N_FRAMES + TBIN, TBIN)
    iso = iso_fraction()
    im = None
    for ax, k in zip(axs, ks):
        H = np.load(Path(data) / k / "hist2d_dt5.npy")
        n = H.sum(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            R = np.log2(np.maximum(H, 0.5) / n / iso[None, :])      # empty bins -> 0.5 counts (finite, deep blue)
        R[n[:, 0] < MIN_N] = np.nan
        im = ax.pcolormesh(t_edges, COS_EDGES, np.ma.masked_invalid(R.T), cmap=DIV, norm=TwoSlopeNorm(0, -1.5, 1.5),
                           shading="flat", rasterized=True)
        ax.grid(False)
        hatch_missing(ax)
        ax.set_yticks([-1, 0, 1])
        ax.set_ylabel("cos θ")
        ax.set_title(TRACKERS[k].label, fontsize=10, pad=3)
    axs[-1].set_xlabel(FRAME_LABEL)
    fig.suptitle(f"Cosine distribution relative to isotropic (Δt = {DT_LONG} frames)", x=0.01, ha="left")
    fig.subplots_adjust(top=1 - 0.75 / fig.get_figheight(), right=0.86, hspace=0.45)
    cb = fig.colorbar(im, cax=fig.add_axes([0.885, 0.3, 0.015, 0.4]), extend="both")
    cb.set_label("log₂(observed / isotropic)")
    return fig


SURFACE_TRACKERS = ["trackmate", "A", "B", "2L300_cells", "2L300_clusters", "2L1000_clusters"]


def fig_surface(data: Path = DATA, trackers=None):
    """3D surface of observed/isotropic per (time, cos) bin at 100-frame x 0.1 resolution. Own meshgrid with
    indexing='ij' (Z[i, j] = time i, cos j; shape asserted), not analysis/utils.plot_3d_distribution."""
    ks = _keys(trackers if trackers is not None else SURFACE_TRACKERS)
    fig = plt.figure(figsize=(14, 4.6 * int(np.ceil(len(ks) / 3)) + 0.4))
    tb, cbn = 2, 2
    ce = COS_EDGES[::cbn]
    iso = iso_fraction(ce)
    tc = np.arange(0, N_FRAMES, TBIN * tb) + TBIN * tb / 2
    for p, k in enumerate(ks):
        H = np.load(Path(data) / k / "hist2d_dt5.npy")
        H = H.reshape(H.shape[0] // tb, tb, -1).sum(1)
        H = H.reshape(H.shape[0], H.shape[1] // cbn, cbn).sum(2)
        n = H.sum(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            Z = (H / n) / iso[None, :]
        Z[n[:, 0] < MIN_N] = np.nan
        T, C = np.meshgrid(tc, (ce[:-1] + ce[1:]) / 2, indexing="ij")
        assert T.shape == Z.shape and np.all(T[:, 0] == tc)
        Zc = np.clip(Z, 0, 3.5)
        col = DIV(np.clip(np.log2(np.nan_to_num(Zc, nan=1) + 1e-3) / 3 + 0.5, 0, 1))
        col[np.isnan(Z)] = matplotlib.colors.to_rgba("#d9d9d9")
        ax = fig.add_subplot(int(np.ceil(len(ks) / 3)), 3, p + 1, projection="3d")
        ax.plot_surface(T, C, np.nan_to_num(Zc, nan=0), facecolors=col, rstride=1, cstride=1, linewidth=0.2,
                        edgecolor="#55555555", shade=False)
        ax.set_xlabel("movie frame", labelpad=5)
        ax.set_ylabel("cos θ", labelpad=5)
        ax.set_zlabel("observed / isotropic", labelpad=5)
        ax.set_title(TRACKERS[k].label, fontsize=10, loc="center")
        ax.view_init(elev=30, azim=55)  # rotated 180 deg about the vertical axis (was -125) at the user's request
        ax.set_zlim(0, 3.5)
        ax.set_xlim(0, N_FRAMES)
        ax.set_ylim(-1, 1)
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.tick_params(labelsize=8, pad=0)
    fig.suptitle(f"Observed / isotropic cosine ratio, 3D view (Δt = {DT_LONG} frames)", x=0.01, ha="left")
    fig.subplots_adjust(wspace=0.05, hspace=0.08, left=0.0, right=0.97, top=0.92, bottom=0.03)
    return fig


# ---- Figs 6-7: MSD ----------------------------------------------------------------------------------------------
def msd_track_relative_table(data: Path, k: str) -> pd.DataFrame:
    return pd.read_csv(Path(data) / k / "msd_track_relative.csv")


def fig_msd_track_relative(data: Path = DATA, trackers=None):
    ks = _keys(trackers)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [2.1, 1]})
    for r in (FIT_SHORT, FIT_LONG):
        axs[0].axvspan(*frames_to_min(r), color="#efefef", lw=0, zorder=0)
    for k in ks:
        t = TRACKERS[k]
        tt = msd_track_relative_table(data, k)
        ok = tt[tt["count"] >= MIN_CHAINS]
        a1 = fit_alpha(ok.lag, ok["mean"], FIT_SHORT)
        a2 = fit_alpha(ok.lag, ok["mean"], FIT_LONG)
        lab = f"{t.short}: α = {a1:.2f} / {a2:.2f}".replace("nan", "n/a")
        axs[0].loglog(frames_to_min(ok.lag), ok["mean"], color=t.color, ls=t.ls, lw=1.4, label=lab)
        axs[1].loglog(frames_to_min(tt.lag), tt["count"], color=t.color, ls=t.ls, lw=1.2)
    x = np.array([0.5, 20])
    axs[0].loglog(x, 3 * x, color="#999999", lw=0.9, ls="--")
    axs[0].loglog(x, 3 * x ** 2, color="#999999", lw=0.9, ls="-.")
    axs[0].text(21, 60, "α = 1", color="#666666", fontsize=8.5, va="center")
    axs[0].text(21, 1200, "α = 2", color="#666666", fontsize=8.5, va="center")
    axs[0].axvline(frames_to_min(51), color="#999999", lw=0.9, ls=":")
    axs[0].text(frames_to_min(51) * 1.06, 0.9, "51-frame\nsmoothing", fontsize=8, color="#666666")
    axs[0].set_xlabel("time since tracklet start (min)")
    axs[0].set_ylabel("MSD (µm²)")
    axs[0].set_title("MSD vs time since tracklet start")
    axs[0].legend(loc="lower right", fontsize=8.3, title="α short / long", title_fontsize=8.3)
    axs[1].axhline(MIN_CHAINS, color="#999999", lw=0.9, ls="--")
    axs[1].set_xlabel("time since tracklet start (min)")
    axs[1].set_ylabel("tracklets contributing")
    axs[1].set_title("Tracklets per lag")
    for ax in axs:
        plain_log_ticks(ax.xaxis)
    fig.suptitle("Track-relative MSD", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def fig_msd_windows(data: Path = DATA, trackers=None):
    ks = _keys(trackers)
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    for ax, w in zip(axs, WINDOWS):
        for r in (FIT_SHORT, FIT_LONG):
            ax.axvspan(*frames_to_min(r), color="#efefef", lw=0, zorder=0)
        for k in ks:
            t = TRACKERS[k]
            m = pd.read_csv(Path(data) / k / "msd_lag_windows.csv")
            m = m[(m.window == w) & (m.n_chains >= MIN_CHAINS_WIN)]
            a1, a2 = fit_alpha(m.lag, m["mean"], FIT_SHORT), fit_alpha(m.lag, m["mean"], FIT_LONG)
            lab = f"{t.short:<17s} {a1:4.2f} / {a2:4.2f}".replace("nan", "n/a ")
            ax.loglog(frames_to_min(m.lag), m["mean"], color=t.color, ls=t.ls, lw=1.3, marker="o", ms=2.5, label=lab)
        x = np.array([0.3, 2])
        ax.loglog(x, 2 * x, color="#999999", lw=0.9, ls="--")
        ax.loglog(x, 2 * x ** 2, color="#999999", lw=0.9, ls="-.")
        ax.set_title(WIN_TITLE[w])
        ax.set_xlabel("lag τ (min)")
        plain_log_ticks(ax.xaxis)
        ax.legend(loc="lower right", prop={"family": "monospace", "size": 7.6}, title="α short / long",
                  title_fontsize=8)
    axs[0].set_ylabel("time-averaged MSD (µm²)")
    fig.suptitle("Time-averaged MSD by movie phase", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


# ---- Figs 8-9: nearest-neighbour distances -----------------------------------------------------------------------
NN_CLUSTER_SERIES = [("trackmate", "all", "TrackMate, all spots (notebook definition)", ":"),
                     ("trackmate", "area>=1000", "TrackMate, spots ≥1000 px²", "-"),
                     ("B", "area>=1000", "B, objects ≥1000 px²", "-"),
                     ("2L300_clusters", "all", "Two-level clusters ≥300 px²", "-"),
                     ("2L1000_clusters", "all", "Two-level clusters ≥1000 px²", "--")]
NN_CELL_SERIES = [("A", "all", "A, all LoG spots", "-"),
                  ("B", "log_cells", "B, LoG spots (<1000 px²)", "-"),
                  ("2L300_cells", "all", "Two-level cells (A300)", "-"),
                  ("2L1000_cells", "all", "Two-level cells (A1000)", "--")]


def _fig_nn(data, series, title, ylabel, count_label, count_log, yticks, legend_outside):
    fig, axs = plt.subplots(2, 1, figsize=(12.5 if legend_outside else 11, 7), sharex=True,
                            gridspec_kw={"height_ratios": [3, 1.4]})
    for k, sub, lab, ls in series:
        d = nn_series(data, k, sub)
        c = TRACKERS[k].color
        axs[0].plot(d.index, roll(d.median_um), color=c, ls=ls, label=lab)
        axs[1].plot(d.index, roll(d.n), color=c, ls=ls)
    shade_episode(axs[0], "episode 750–1600")
    shade_episode(axs[1])
    axs[0].set_yscale("log")
    axs[0].set_yticks(yticks)
    plain_log_ticks(axs[0].yaxis)
    axs[0].set_ylabel(ylabel)
    axs[0].set_title("Median nearest-neighbour distance")
    if legend_outside:
        axs[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    else:
        axs[0].legend(loc="upper left")
    if count_log:
        axs[1].set_yscale("log")
        plain_log_ticks(axs[1].yaxis)
    else:
        axs[1].set_ylim(bottom=0)
    axs[1].set_ylabel(count_label)
    axs[1].set_title("Objects per frame")
    axs[1].set_xlabel(FRAME_LABEL)
    axs[1].set_xlim(0, N_FRAMES)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def fig_nn_clusters(data: Path = DATA):
    return _fig_nn(data, NN_CLUSTER_SERIES, "Inter-cluster nearest-neighbour distance", "distance (µm)",
                   "objects / frame", True,
                   [50, 100, 200, 300, 500, 700], legend_outside=True)


def fig_nn_cells(data: Path = DATA):
    return _fig_nn(data, NN_CELL_SERIES, "Cell–cell nearest-neighbour distance", "distance (µm)",
                   "cell spots / frame", False,
                   [20, 30, 50, 70, 100, 150], legend_outside=False)


# ---- Figs 10-13: extras ------------------------------------------------------------------------------------------
def fig_counts(data: Path = DATA, trackers=None):
    ks = _keys(trackers)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for k in ks:
        t = TRACKERS[k]
        c = pd.read_csv(Path(data) / k / "counts_per_frame.csv")
        c = c[c.subset == "all"].set_index("frame").n.reindex(range(N_FRAMES))
        ax.plot(c.index, roll(c, 11), color=t.color, ls=t.ls, label=t.label)
    c = pd.read_csv(Path(data) / "B" / "counts_per_frame.csv")
    c = c[c.subset == "area>=1000"].set_index("frame").n.reindex(range(N_FRAMES))
    ax.plot(c.index, roll(c, 11), color=TRACKERS["B"].color, ls=":", label="B: objects ≥1000 px² only")
    shade_episode(ax, "episode 750–1600")
    ax.set_yscale("log")
    plain_log_ticks(ax.yaxis)
    ax.set_xlabel(FRAME_LABEL)
    ax.set_ylabel("linked objects per frame")
    ax.set_xlim(0, N_FRAMES)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Linked objects per frame", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def fig_speed(data: Path = DATA, trackers=None):
    ks = _keys(trackers)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, w in zip(axs, WINDOWS):
        for k in ks:
            t = TRACKERS[k]
            h = pd.read_csv(Path(data) / k / "speed_hist_dt5.csv")
            h = h[h.window == w]
            if h["count"].sum() < 300:
                continue
            dens = h["count"] / h["count"].sum() / np.log10(h.hi / h.lo)
            ax.plot(np.sqrt(h.lo * h.hi), dens, color=t.color, ls=t.ls, label=t.label)
        ax.set_xscale("log")
        ax.set_xlim(1e-2, 20)
        plain_log_ticks(ax.xaxis)
        ax.set_title(WIN_TITLE[w])
        ax.set_xlabel(f"speed over Δt = {DT_LONG} frames (µm/min)")
    axs[0].set_ylabel("density per log₁₀(speed)")
    axs[0].legend(handles=[Line2D([], [], color=TRACKERS[k].color, ls=TRACKERS[k].ls, label=TRACKERS[k].label)
                           for k in ks], fontsize=8, loc="upper left")
    fig.suptitle(f"Speed distributions (Δt = {DT_LONG} frames)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def fig_stationary(data: Path = DATA, trackers=None):
    ks = _keys(trackers)
    fig, axs = plt.subplots(2, 1, figsize=(12.5, 7), sharex=True)
    for k in ks:
        t = TRACKERS[k]
        b = bins(data, k, "edge")
        axs[0].plot(b.tc, 100 * b.frac_zero, color=t.color, ls=t.ls, label=t.label)
        b5 = bins(data, k, "dt5")
        axs[1].plot(b5.tc, b5.median_speed_um_min.where(b5.n >= MIN_N), color=t.color, ls=t.ls)
    shade_episode(axs[0])
    shade_episode(axs[1])
    axs[0].set_ylabel("zero-length edges (%)")
    axs[0].set_title("Zero-length per-edge displacements")
    axs[0].legend(fontsize=8.3, loc="upper left", bbox_to_anchor=(1.01, 1))
    axs[1].set_ylabel("median speed (µm/min)")
    axs[1].set_title(f"Median speed, Δt = {DT_LONG} frames (zeros included)")
    axs[1].set_yscale("log")
    axs[1].set_yticks([0.2, 0.3, 0.5, 1, 2, 3, 4])
    plain_log_ticks(axs[1].yaxis)
    axs[1].set_xlabel(FRAME_LABEL)
    axs[1].set_xlim(0, N_FRAMES)
    fig.suptitle("Stationary edges and median speed", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


ANGLE_TRACKERS = ["trackmate", "A", "B", "2L300_cells"]
WAVE_ANGLE_DEG = float(np.degrees(np.arctan2(WAVE[1], WAVE[0])))     # direction of wave travel, math coords


def fig_angles(data: Path = DATA, trackers=None):
    ks = _keys(trackers if trackers is not None else ANGLE_TRACKERS)
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, mode in zip(axs, ["edge", "dt5"]):
        for k in ks:
            t = TRACKERS[k]
            h = pd.read_csv(Path(data) / k / f"angle_hist_{mode}.csv")
            h = h[h.window == "0-300"]
            r = h["count"] / h["count"].mean()
            ax.plot(np.degrees((h.lo + h.hi) / 2), r, color=t.color, ls=t.ls, label=t.label, drawstyle="steps-mid")
        ax.axhline(1, color="#444444", lw=0.7)
        for a, txt in [(WAVE_ANGLE_DEG, "wave travel"), (WAVE_ANGLE_DEG + 180, "toward source")]:
            ax.axvline(a, color="#999999", ls="--", lw=0.9)
            ax.text(a + 3, 1.45, txt, fontsize=8.5, color="#555555")
        ax.set_xlim(-180, 180)
        ax.set_xticks(range(-180, 181, 45))
        ax.set_ylim(0.6, 1.55)
        ax.set_xlabel("displacement direction (deg; 0 = right, 90 = up)")
        ax.set_title(MODE_TITLE[mode])
    axs[0].set_ylabel("count / mean count")
    axs[1].legend(fontsize=8.3, loc="lower center", ncol=2)
    fig.suptitle("Displacement directions, frames 0–300", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


# ---- registry of report figures ----------------------------------------------------------------------------------
FIGURES = {
    "01_mean_cosine_vs_time": ("Mean cosine vs time", fig_mean_cosine),
    "02_extreme_cosine_fractions": ("Extreme-cosine fractions vs time", fig_extremes),
    "03_cos_time_hist2d_colnorm": ("Cosine distribution vs time (column-normalised)", fig_hist2d),
    "04_cos_time_ratio_to_isotropic": ("Cosine distribution relative to isotropic (Δt = 5 frames)", fig_ratio),
    "05_cos_time_3d_ratio_surface": ("Observed / isotropic cosine ratio, 3D view (Δt = 5 frames)", fig_surface),
    "06_msd_track_relative": ("Track-relative MSD", fig_msd_track_relative),
    "07_msd_time_windows": ("Time-averaged MSD by movie phase", fig_msd_windows),
    "08_nn_inter_cluster_distance": ("Inter-cluster nearest-neighbour distance", fig_nn_clusters),
    "09_nn_cell_spacing": ("Cell–cell nearest-neighbour distance", fig_nn_cells),
    "10_objects_per_frame": ("Linked objects per frame", fig_counts),
    "11_speed_distributions": ("Speed distributions (Δt = 5 frames)", fig_speed),
    "12_stationary_edges_and_speed": ("Stationary edges and median speed", fig_stationary),
    "13_early_direction_histogram": ("Displacement directions, frames 0–300", fig_angles),
}


def check_against_pipeline() -> None:
    """Cross-check the copied constants and colours against compute.py / registry.py (needs the rappel setup)."""
    sys.path.insert(0, str(HERE))
    import compute  # noqa: E402
    import registry  # noqa: E402
    assert compute.UM_PER_PX == UM_PER_PX and compute.SEC_PER_FRAME == SEC_PER_FRAME
    assert compute.DT_LONG == DT_LONG and compute.TBIN == TBIN and compute.EXTREME == EXTREME
    assert np.allclose(compute.COS_EDGES, COS_EDGES) and registry.N_FRAMES == N_FRAMES
    w = np.array(WAVE) / np.linalg.norm(WAVE)
    assert np.allclose(compute.WAVE, w)
    for k, s in registry.REGISTRY.items():
        t = TRACKERS[k]
        assert (s.color, s.ls, s.level, s.default) == (t.color, t.ls, t.level, t.default), k
    # alpha fits must reproduce data/key_numbers.json
    K = key_numbers(DATA)
    for k in DEFAULT:
        tt = msd_track_relative_table(DATA, k)
        tt = tt[tt["count"] >= MIN_CHAINS]
        for name, rng in [("short", FIT_SHORT), ("long", FIT_LONG)]:
            a, ref = fit_alpha(tt.lag, tt["mean"], rng), K["msd_track_relative_alpha"][k][name]
            assert (np.isnan(a) and np.isnan(ref)) or round(a, 2) == ref, (k, name, a, ref)
    print("check: constants, colours and MSD α fits match compute.py / registry.py / key_numbers.json")


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        check_against_pipeline()
    FIG_DIR.mkdir(exist_ok=True)
    for name, (_, fn) in FIGURES.items():
        fig = fn(DATA)
        fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
        plt.close(fig)
        print("wrote", f"figures_report/{name}.png")


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
