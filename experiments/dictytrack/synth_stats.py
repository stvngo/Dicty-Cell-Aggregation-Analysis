"""Image and tracking statistics used to calibrate the synthetic movies against the real one.

The same functions run on the real `timeconvol` movie (with the exp 01/02 replica detections
and links) and on a synthetic movie (with its own threshold-99 detections and AKT links), so
the two can be put side by side (`compare_stats`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max

PEAK_THRESHOLDS = (40, 70)


def frame_stats(movie, frames, thr: float = 99.0) -> pd.DataFrame:
    """Per-frame intensity percentiles, fraction of pixels above `thr`, and a rough count of
    visible cells = local maxima of the (sigma 1.5 px) smoothed frame above 40 / 70 that are
    at least 3 px apart. The time-convolved blobs are flat-topped squares (5x5 max filter),
    hence the smoothing."""
    rows = []
    for f in frames:
        img = np.asarray(movie[f])
        pc = np.percentile(img, [5, 25, 50, 75, 95, 99])
        sm = gaussian_filter(img.astype(np.float32), 1.5)
        r = {"FRAME": int(f), "mean": float(img.mean()), **{f"p{q}": float(v) for q, v in zip([5, 25, 50, 75, 95, 99], pc)},
             f"frac_gt_{int(thr)}": float((img > thr).mean())}
        for t in PEAK_THRESHOLDS:
            r[f"n_peaks_{t}"] = int(len(peak_local_max(sm, min_distance=3, threshold_abs=t, exclude_border=False)))
        rows.append(r)
    return pd.DataFrame(rows)


def spot_stats(spots: pd.DataFrame, edges: pd.DataFrame | None, n_frames: int, bin_size: int,
               min_area: float = 19.0) -> pd.DataFrame:
    """Per time-bin statistics of a detection/tracking result in FORWARD time:
    spots/frame (AREA >= min_area), area quantiles, and per-edge displacement quantiles
    (consecutive-frame edges only)."""
    s = spots[spots.AREA >= min_area - 1e-6]
    s = s.assign(BIN=(s.FRAME // bin_size) * bin_size)
    g = s.groupby("BIN")
    out = pd.DataFrame({
        "spots_per_frame": g.size() / bin_size,
        "area_p50": g.AREA.median(), "area_p90": g.AREA.quantile(0.9), "area_max": g.AREA.max(),
        "area_sum_per_frame": g.AREA.sum() / bin_size,
    })
    if edges is not None and len(edges):
        idx = spots.set_index("ID")
        a = idx.loc[edges.SPOT_SOURCE_ID]
        b = idx.loc[edges.SPOT_TARGET_ID]
        dt = b.FRAME.to_numpy() - a.FRAME.to_numpy()
        d = np.hypot(b.POSITION_X.to_numpy() - a.POSITION_X.to_numpy(), b.POSITION_Y.to_numpy() - a.POSITION_Y.to_numpy())
        e = pd.DataFrame({"BIN": (np.minimum(a.FRAME.to_numpy(), b.FRAME.to_numpy()) // bin_size) * bin_size,
                          "d": d, "dt": np.abs(dt)})
        e = e[e.dt == 1]
        ge = e.groupby("BIN").d
        out = out.join(pd.DataFrame({"disp_p50": ge.median(), "disp_p90": ge.quantile(0.9),
                                     "disp_p99": ge.quantile(0.99), "edges_per_frame": ge.size() / bin_size}))
    out.index.name = "BIN"
    return out.reset_index()


def pixel_acf(movie, t0: int, t1: int, lags=(1, 2, 5, 10, 20, 30, 50, 80), step: int = 4) -> dict:
    """Temporal autocorrelation of pixel time series (every `step`-th pixel), frames t0..t1."""
    X = np.asarray(movie[t0:t1, ::step, ::step], dtype=np.float32).reshape(t1 - t0, -1)
    X = X - X.mean(0)
    v = float((X * X).mean())
    return {int(L): float((X[:-L] * X[L:]).mean() / v) for L in lags if L < t1 - t0}


def area_hist(spots: pd.DataFrame, frames, bins=(19, 30, 50, 80, 120, 200, 400, 1000, 3000, 20000)) -> np.ndarray:
    s = spots[(spots.AREA >= 19 - 1e-6) & spots.FRAME.isin(list(frames))]
    h, _ = np.histogram(s.AREA, bins=bins)
    return h / max(h.sum(), 1)
