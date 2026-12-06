"""Calibration evidence: a synthetic benchmark run vs. the real movie.

usage: python compare_real.py <synth run dir> [--real <real_stats run dir>] [--no-track]

Synthetic frames are mapped to "equivalent" real frames piecewise-linearly through the phase
schedule (synthetic u_stream <-> real frame 1000, u_cluster <-> real 2200; the real movie is
4000 frames, the default synthetic one 1000 frames, so the synthetic movie is time-compressed).
Writes <run>/calib/: frame_stats.csv, spot_stats.csv, stats_vs_real.png, frames_vs_real.png,
crops_vs_real.png, calib_table.csv, plus the threshold-99 baseline tracking (spots/edges parquet)
which baselines.py reuses.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.io import REPO, Tracking, save_tracking  # noqa: E402
from dictytrack.synth_stats import frame_stats, pixel_acf, spot_stats  # noqa: E402
from pipeline import EXP, load_bench, trackmate_baseline  # noqa: E402

REAL_N = 4000


def real_frame_of(f, p):
    T = p["n_frames"]
    us, uc = p["u_stream"] * (T - 1), p["u_cluster"] * (T - 1)
    if p["u_stream"] > 1.0:                         # no aggregation: early carpet only
        return f / max(T - 1, 1) * 900
    return float(np.interp(f, [0, us, uc, T - 1], [0, 1000, 2200, REAL_N - 1]))


def latest_real():
    c = sorted((EXP / "runs").glob("*-real_stats"))
    return c[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--real", default=None)
    ap.add_argument("--no-track", action="store_true")
    a = ap.parse_args()
    run = Path(a.run)
    out = run / "calib"; out.mkdir(exist_ok=True)
    real_dir = Path(a.real) if a.real else latest_real()
    movie, gt, p = load_bench(run)
    T = movie.shape[0]
    real = np.load(REPO / "experiments/_cache/timeconvol.npy", mmap_mode="r")
    rfs = pd.read_csv(real_dir / "frame_stats.csv")
    rss = pd.read_csv(real_dir / "spot_stats.csv")
    rah = json.loads((real_dir / "area_hist.json").read_text())

    step = max(T // 40, 1)
    fs = frame_stats(movie, range(0, T, step))
    fs["REAL_FRAME"] = [real_frame_of(f, p) for f in fs.FRAME]
    fs.to_csv(out / "frame_stats.csv", index=False)
    bin_size = max(T // 20, 10)
    if not a.no_track:
        tr = trackmate_baseline(movie, 99.0)
        save_tracking(tr, out / "thr99")
    else:
        from dictytrack.io import load_tracking
        tr = load_tracking(out / "thr99")
    ss = spot_stats(tr.spots, tr.edges, T, bin_size)
    ss["REAL_FRAME"] = [real_frame_of(b + bin_size / 2, p) for b in ss.BIN]
    ss.to_csv(out / "spot_stats.csv", index=False)
    rss["REAL_FRAME"] = rss.BIN + 50
    ncell = gt.groupby("FRAME").size()

    # ---- curves
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.5), dpi=90)
    def pl(ax, xr, yr, xs, ys, title, logy=False):
        ax.plot(xr, yr, "k-", label="real"); ax.plot(xs, ys, "o-", color="#d62728", ms=3, label="synthetic")
        ax.set_title(title, fontsize=9); ax.set_xlabel("(equivalent) real frame")
        if logy: ax.set_yscale("log")
        ax.legend(fontsize=8)
    pl(axs[0, 0], rss.REAL_FRAME, rss.spots_per_frame, ss.REAL_FRAME, ss.spots_per_frame, "threshold-99 spots / frame (AREA>=19)", True)
    axs[0, 0].plot([real_frame_of(f, p) for f in ncell.index[::step]], ncell.values[::step], ":", color="#d62728", label="synthetic: true cells in view")
    axs[0, 0].legend(fontsize=8)
    pl(axs[0, 1], rss.REAL_FRAME, rss.area_p90, ss.REAL_FRAME, ss.area_p90, "spot AREA p90 (px^2), thr 99", True)
    axs[0, 1].plot(rss.REAL_FRAME, rss.area_p50, "k--", lw=0.8); axs[0, 1].plot(ss.REAL_FRAME, ss.area_p50, "--", color="#d62728", lw=0.8)
    pl(axs[0, 2], rss.REAL_FRAME, rss.disp_p50, ss.REAL_FRAME, ss.disp_p50, "per-edge displacement p50 (solid) / p90 (dashed), px/frame")
    axs[0, 2].plot(rss.REAL_FRAME, rss.disp_p90, "k--"); axs[0, 2].plot(ss.REAL_FRAME, ss.disp_p90, "--", color="#d62728")
    pl(axs[1, 0], rfs.FRAME, rfs.frac_gt_99, fs.REAL_FRAME, fs.frac_gt_99, "fraction of pixels > 99")
    pl(axs[1, 1], rfs.FRAME, rfs.n_peaks_40, fs.REAL_FRAME, fs.n_peaks_40, "visible-cell estimate: local maxima > 40")
    for q, ls in [("p50", "-"), ("p95", "--"), ("p99", ":")]:
        axs[1, 2].plot(rfs.FRAME, rfs[q], "k" + ls, label=f"real {q}")
        axs[1, 2].plot(fs.REAL_FRAME, fs[q], ls, color="#d62728", label=f"synth {q}")
    axs[1, 2].set_title("intensity percentiles", fontsize=9); axs[1, 2].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(out / "stats_vs_real.png"); plt.close(fig)

    # ---- frames side by side
    us = p["u_stream"] if p["u_stream"] <= 1 else 0.5
    sf = [int(0.1 * T), int(min(0.5 * (p["u_stream"] + p["u_cluster"]), 0.5) * T) if p["u_stream"] <= 1 else int(0.5 * T), int(0.9 * T)]
    rf = [int(round(real_frame_of(f, p))) for f in sf]
    for name, crop in [("frames_vs_real.png", None), ("crops_vs_real.png", (192, 320))]:
        fig, axs = plt.subplots(2, 3, figsize=(15, 10.2), dpi=80)
        for i, (s_, r_) in enumerate(zip(sf, rf)):
            for j, (img, lab) in enumerate([(real[r_], f"REAL frame {r_}"), (movie[s_], f"SYNTHETIC frame {s_}")]):
                im = np.asarray(img)
                if crop: im = im[crop[0]:crop[1], crop[0]:crop[1]]
                axs[j, i].imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                axs[j, i].set_title(lab, fontsize=10); axs[j, i].set_xticks([]); axs[j, i].set_yticks([])
        fig.tight_layout(); fig.savefig(out / name); plt.close(fig)

    # ---- histogram + table
    stages = {"early": (0, 900), "stream": (1100, 2000), "cluster": (2200, 4000)}
    rows = []
    for st, (lo, hi) in stages.items():
        sm = [f for f in range(T) if lo <= real_frame_of(f, p) < hi]
        if not sm:
            continue
        rsel = rfs[(rfs.FRAME >= lo) & (rfs.FRAME < hi)]; ssel = fs[fs.FRAME.isin(sm)]
        rsp = rss[(rss.REAL_FRAME >= lo) & (rss.REAL_FRAME < hi)]; ssp = ss[(ss.REAL_FRAME >= lo) & (ss.REAL_FRAME < hi)]
        hreal = np.histogram(np.asarray(real[lo:hi:25]).ravel(), bins=np.arange(0, 257, 8), density=True)[0]
        hsyn = np.histogram(np.asarray(movie[sm[0]:sm[-1] + 1:max(len(sm) // 20, 1)]).ravel(), bins=np.arange(0, 257, 8), density=True)[0]
        rows.append({"stage": st, "real_frames": f"{lo}-{hi}", "synth_frames": f"{sm[0]}-{sm[-1]}",
                     "spots/frame real": rsp.spots_per_frame.mean(), "spots/frame synth": ssp.spots_per_frame.mean(),
                     "area p50 real": rsp.area_p50.median(), "area p50 synth": ssp.area_p50.median(),
                     "area p90 real": rsp.area_p90.median(), "area p90 synth": ssp.area_p90.median(),
                     "disp p50 real": rsp.disp_p50.median(), "disp p50 synth": ssp.disp_p50.median(),
                     "disp p90 real": rsp.disp_p90.median(), "disp p90 synth": ssp.disp_p90.median(),
                     "frac>99 real": rsel.frac_gt_99.mean(), "frac>99 synth": ssel.frac_gt_99.mean(),
                     "peaks>40 real": rsel.n_peaks_40.mean(), "peaks>40 synth": ssel.n_peaks_40.mean(),
                     "p50 real": rsel.p50.mean(), "p50 synth": ssel.p50.mean(),
                     "p95 real": rsel.p95.mean(), "p95 synth": ssel.p95.mean(),
                     "hist L1 (8-level bins)": float(np.abs(hreal - hsyn).sum() * 8),
                     "true cells in view": float(gt[gt.FRAME.isin(sm)].groupby("FRAME").size().mean())})
    tab = pd.DataFrame(rows).set_index("stage").T
    tab.to_csv(out / "calib_table.csv")
    print(tab.to_string(float_format=lambda v: f"{v:.3g}"))
    acf = pixel_acf(movie, 0, min(T, 500))
    (out / "acf.json").write_text(json.dumps({"synthetic_0-500": acf, "real": json.loads((real_dir / "acf.json").read_text())}, indent=1))
    print("acf synth", {k: round(v, 3) for k, v in acf.items()})


if __name__ == "__main__":
    main()
