"""Alternative detectors (beyond TrackMate's threshold-99 replica).

All return a spot DataFrame: FRAME, POSITION_X, POSITION_Y, AREA (px^2, or NaN), QUALITY,
in pixel coordinates with pixel centres at integers (TrackMate convention).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ST4 = ndi.generate_binary_structure(2, 1)


def threshold_components(img: np.ndarray, frame: int, thr: float, min_area: int = 19) -> pd.DataFrame:
    """Connected components of img > thr (pixel centroid), like the replica but without contour simplification."""
    lab, n = ndi.label(img > thr, structure=ST4)
    if n == 0:
        return pd.DataFrame(columns=["FRAME", "POSITION_X", "POSITION_Y", "AREA", "QUALITY"])
    idx = np.arange(1, n + 1)
    area = ndi.sum_labels(np.ones_like(lab), lab, idx)
    cy, cx = np.array(ndi.center_of_mass(np.ones_like(lab), lab, idx)).T
    q = ndi.mean(img, lab, idx)
    df = pd.DataFrame({"FRAME": frame, "POSITION_X": cx, "POSITION_Y": cy, "AREA": area, "QUALITY": q})
    return df[df.AREA >= min_area].reset_index(drop=True)


def log_blobs(img: np.ndarray, frame: int, radius: float = 3.0, min_quality: float = 2.0,
              min_intensity: float = 0.0) -> pd.DataFrame:
    """TrackMate-style LoG detector: sigma = r/sqrt(2), scale-normalised -LoG, 3x3 local maxima,
    quality threshold, sub-pixel refinement by a quadratic fit around each maximum."""
    f = img.astype(np.float32)
    s = radius / np.sqrt(2)
    L = -ndi.gaussian_laplace(f, s) * s * s
    mx = ndi.maximum_filter(L, size=3)
    pk = (L == mx) & (L > min_quality) & (ndi.gaussian_filter(f, s) > min_intensity)
    ys, xs = np.nonzero(pk)
    # quadratic sub-pixel refinement
    H, W = L.shape
    ok = (xs > 0) & (xs < W - 1) & (ys > 0) & (ys < H - 1)
    dx = np.zeros(len(xs)); dy = np.zeros(len(xs))
    x, y = xs[ok], ys[ok]
    gx = (L[y, x + 1] - L[y, x - 1]) / 2; gxx = L[y, x + 1] - 2 * L[y, x] + L[y, x - 1]
    gy = (L[y + 1, x] - L[y - 1, x]) / 2; gyy = L[y + 1, x] - 2 * L[y, x] + L[y - 1, x]
    dx[ok] = np.clip(-gx / np.where(gxx == 0, -1, gxx), -0.5, 0.5)
    dy[ok] = np.clip(-gy / np.where(gyy == 0, -1, gyy), -0.5, 0.5)
    return pd.DataFrame({"FRAME": frame, "POSITION_X": xs + dx, "POSITION_Y": ys + dy,
                         "AREA": np.pi * radius ** 2, "QUALITY": L[ys, xs]})


def threshold_watershed(img: np.ndarray, frame: int, thr: float = 70, sigma: float = 1.5, h: float = 4.0,
                        min_area: int = 12) -> pd.DataFrame:
    """Foreground img > thr, split touching cells by watershed on the smoothed intensity with
    h-maxima markers. One spot per watershed region (intensity-weighted centroid)."""
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed
    fg = img > thr
    sm = ndi.gaussian_filter(img.astype(np.float32), sigma)
    markers, _ = ndi.label(h_maxima(sm, h) & fg, structure=ST4)
    lab = watershed(-sm, markers, mask=fg)
    n = lab.max()
    if n == 0:
        return pd.DataFrame(columns=["FRAME", "POSITION_X", "POSITION_Y", "AREA", "QUALITY"])
    idx = np.arange(1, n + 1)
    area = ndi.sum_labels(np.ones_like(lab), lab, idx)
    cy, cx = np.array(ndi.center_of_mass(img.astype(np.float32), lab, idx)).T
    q = ndi.mean(img, lab, idx)
    df = pd.DataFrame({"FRAME": frame, "POSITION_X": cx, "POSITION_Y": cy, "AREA": area, "QUALITY": q})
    return df[df.AREA >= min_area].reset_index(drop=True)


def run_movie(fn, movie, frame_pairs, n_jobs: int = 16, **kw) -> pd.DataFrame:
    """Apply a per-frame detector over (movie_index, output_frame) pairs in parallel."""
    from joblib import Parallel, delayed
    pairs = list(frame_pairs)
    dfs = Parallel(n_jobs=n_jobs, batch_size=8)(delayed(fn)(np.asarray(movie[m]), f, **kw) for m, f in pairs)
    df = pd.concat(dfs, ignore_index=True)
    df.insert(0, "ID", np.arange(len(df), dtype=np.int64))
    return df
