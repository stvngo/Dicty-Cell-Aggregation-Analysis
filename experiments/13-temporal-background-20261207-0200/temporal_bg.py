"""Temporal background model (experiment 13).

Problem tackled (open directions 1, 2026-12-07): after exp 11 the remaining false "cells" are background TEXTURE that is
static or slowly drifting: the stationary long-lived tracks of 31_2 (18% of Tracker A's long tracks; half of them with no
object in DIC, exp 12) and 5_2 after frame ~3100, where every per-frame rule fails (DIC support ~19-20%, exp 11). Cells
move (median ~0.6-0.9 um/min, i.e. many cell diameters per hour); texture and background drift do not, or barely.

Model: B_t(x, y) = per-pixel temporal median of the movie over [t - W/2, t + W/2] (W = 301 frames = 75 min by default),
evaluated on frames sampled every `sample_step`, at anchor times every `anchor_step` frames and linearly interpolated in
between. The residual img_t - B_t keeps what MOVES and removes what stays put for ~an hour. Cells that genuinely sit
still for > W/2 fade too -- reported as a cost, not hidden. Detection on the residual reuses exp 11's relative LoG.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "11-background-relative-detection-20261207-0018"))
from relative_detect import RelParams, lower_tail_sigma  # noqa: E402


@dataclass
class TBParams:
    window: int = 301          # frames (75 min)
    sample_step: int = 10      # frames sampled inside the window for the median
    anchor_step: int = 25      # background computed every anchor_step frames, linear in between
    log_radius: float = 3.0
    k_snr: float = 1.5
    k_contrast: float = 1.0
    abs_floor: float = 0.0     # optional raw-intensity floor (exp 11's combined rule); 0 = off
    spatial_smooth: float = 1.0  # px, Gaussian on the background to avoid pixel noise in the median

    def to_dict(self):
        return asdict(self)


def anchors_background(movie: np.ndarray, p: TBParams):
    """Background at anchor frames: (anchor_times, stack[A, H, W] float32)."""
    T = movie.shape[0]
    times = np.arange(0, T, p.anchor_step)
    if times[-1] != T - 1:
        times = np.append(times, T - 1)
    out = np.empty((len(times),) + movie.shape[1:], np.float32)
    half = p.window // 2
    for i, t in enumerate(times):
        lo, hi = max(0, t - half), min(T, t + half + 1)
        idx = np.arange(lo, hi, p.sample_step)
        med = np.median(np.asarray(movie[idx], dtype=np.float32), axis=0)
        out[i] = ndi.gaussian_filter(med, p.spatial_smooth) if p.spatial_smooth > 0 else med
    return times, out


def background_at(t: int, times: np.ndarray, stack: np.ndarray) -> np.ndarray:
    j = np.searchsorted(times, t)
    if j < len(times) and times[j] == t:
        return stack[j]
    j0, j1 = max(j - 1, 0), min(j, len(times) - 1)
    if j0 == j1:
        return stack[j0]
    w = (t - times[j0]) / (times[j1] - times[j0])
    return (1 - w) * stack[j0] + w * stack[j1]


def detect_frame(img: np.ndarray, B: np.ndarray, frame: int, p: TBParams) -> pd.DataFrame:
    import math
    r = img.astype(np.float32) - B
    sig = lower_tail_sigma(r, 1.0)
    s = p.log_radius / math.sqrt(2)
    L = -ndi.gaussian_laplace(r, s) * s * s
    sigL = lower_tail_sigma(L, 1e-3)
    G = ndi.gaussian_filter(r, s)
    pk = (L == ndi.maximum_filter(L, size=3)) & (L >= p.k_snr * sigL) & (G >= p.k_contrast * sig)
    if p.abs_floor > 0:
        pk &= ndi.gaussian_filter(img.astype(np.float32), s) > p.abs_floor
    ys, xs = np.nonzero(pk)
    H, W = L.shape
    dx = np.zeros(len(xs)); dy = np.zeros(len(xs))
    ok = (xs > 0) & (xs < W - 1) & (ys > 0) & (ys < H - 1)
    x, y = xs[ok], ys[ok]
    gx = (L[y, x + 1] - L[y, x - 1]) / 2; gxx = L[y, x + 1] - 2 * L[y, x] + L[y, x - 1]
    gy = (L[y + 1, x] - L[y - 1, x]) / 2; gyy = L[y + 1, x] - 2 * L[y, x] + L[y - 1, x]
    dx[ok] = np.clip(-gx / np.where(gxx == 0, -1, gxx), -0.5, 0.5)
    dy[ok] = np.clip(-gy / np.where(gyy == 0, -1, gyy), -0.5, 0.5)
    return pd.DataFrame({"FRAME": frame, "POSITION_X": xs + dx, "POSITION_Y": ys + dy, "AREA": np.pi * p.log_radius ** 2,
                         "QUALITY": L[ys, xs], "SNR": L[ys, xs] / sigL, "CONTRAST": G[ys, xs] / sig,
                         "BG": B[ys, xs], "SIGMA": sig, "RADIUS": p.log_radius})


def _worker(args):
    imgs, Bs, frames, p = args
    return pd.concat([detect_frame(i, b, f, p) for i, b, f in zip(imgs, Bs, frames)], ignore_index=True)


def detect_movie(movie: np.ndarray, p: TBParams, n_jobs: int = 16, log=print) -> pd.DataFrame:
    import time
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    movie = np.asarray(movie)
    times, stack = anchors_background(movie, p)
    log(f"  temporal background: {len(times)} anchors in {time.time() - t0:.0f}s")
    T = movie.shape[0]
    chunks = [list(range(i, min(i + 25, T))) for i in range(0, T, 25)]
    dfs = []
    with ProcessPoolExecutor(n_jobs) as ex:
        for b in range(0, len(chunks), n_jobs):  # bounded memory: n_jobs chunks of backgrounds at a time
            jobs = [([movie[f] for f in c], [background_at(f, times, stack) for f in c], c, p) for c in chunks[b:b + n_jobs]]
            dfs += list(ex.map(_worker, jobs))
    df = pd.concat(dfs, ignore_index=True)
    df.insert(0, "ID", np.arange(len(df), dtype=np.int64))
    log(f"  detection: {len(df)} spots in {time.time() - t0:.0f}s")
    return df
