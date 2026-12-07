"""Background-relative detection (experiment 11).

Problem tackled (open problem 1 of 2026-12-06): every cutoff so far was an ABSOLUTE grey level -- threshold 99 for
clusters, smoothed intensity > 40 for LoG cells. The background is not constant: Capture 4's falls from ~50 to ~10 as
cells aggregate, 31_2's sits at 36-52 (right at the LoG floor), 5_2's climbs to ~94 after frame ~2350. Absolute cutoffs
then admit background texture as cells (57-75% of late LoG spots within 15 grey levels of background in 31_2/5_2) and
segment background as one giant cluster (5_2 after ~3100).

Here every cutoff is measured from the frame's own LOCAL background B(x, y) and noise level sigma:
* B: a low percentile (default 20th) in a ~64 px window, computed on a 4x block-averaged copy and smoothed back to
  full size, so cells and clusters do not pull it up;
* residual r = img - B; sigma = robust lower-tail spread of r (median - 15.87th percentile), so bright cells do not
  inflate it;
* cells: LoG peaks of r with LoG response >= k_snr x (the same lower-tail spread of the LoG response) AND smoothed
  residual >= k_contrast x sigma;
* clusters: 4-connected regions of r > cluster_delta grey levels, >= cluster_min_area px (two-level structure as in
  exp 10). cluster_delta is calibrated on Capture 4 to reproduce the threshold-99 cluster masks there.
Nothing here modifies earlier experiments; exp 10's linking / event code is imported unchanged.
"""
from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "10-two-level-tracker-20261206-0414"))

ST4 = ndi.generate_binary_structure(2, 1)
LOWER_TAIL = 15.865525393145707  # percentile at -1 sigma of a Gaussian


@dataclass
class RelParams:
    bg_block: int = 4            # block-average factor for the background estimate
    bg_window: int = 16          # percentile-filter window in blocks (16 x 4 = 64 px)
    bg_percentile: float = 20.0
    log_radius: float = 3.0
    k_snr: float = 4.0           # LoG response / LoG noise
    k_contrast: float = 2.0      # smoothed residual / sigma
    sigma_floor: float = 1.0     # grey levels (uint8 quantisation)
    cluster_delta: float = 85.0  # residual grey levels for cluster masks (calibrated on Capture 4)
    cluster_min_area: int = 300
    mask_margin: int = 2
    abs_floor: float = 0.0       # if > 0, ALSO require Gaussian-smoothed raw intensity > abs_floor (combined rule; see
                                 # README: relative cutoffs alone over-detect on dark clean backgrounds, the absolute floor
                                 # alone over-detects on raised ones; requiring both matched or beat either in every window)

    def to_dict(self):
        return asdict(self)


def background(img: np.ndarray, p: RelParams) -> np.ndarray:
    f = img.astype(np.float32)
    H, W = f.shape
    b = p.bg_block
    small = f[: H // b * b, : W // b * b].reshape(H // b, b, W // b, b).mean(axis=(1, 3))
    low = ndi.percentile_filter(small, p.bg_percentile, size=p.bg_window, mode="reflect")
    low = ndi.gaussian_filter(low, p.bg_window / 4)
    B = ndi.zoom(low, (H / low.shape[0], W / low.shape[1]), order=1)
    return B[:H, :W]


def lower_tail_sigma(x: np.ndarray, floor: float) -> float:
    med = float(np.median(x))
    return max(med - float(np.percentile(x, LOWER_TAIL)), floor)


def frame_stats(img: np.ndarray, p: RelParams):
    B = background(img, p)
    r = img.astype(np.float32) - B
    sig = lower_tail_sigma(r, p.sigma_floor)
    return B, r, sig


def detect_cells(img: np.ndarray, frame: int, p: RelParams, exclude: np.ndarray | None = None):
    """LoG peaks with relative cutoffs. Returns spots with SNR and CONTRAST columns (+ frame stats)."""
    B, r, sig = frame_stats(img, p)
    s = p.log_radius / math.sqrt(2)
    L = -ndi.gaussian_laplace(r, s) * s * s
    sigL = lower_tail_sigma(L, 1e-3)
    G = ndi.gaussian_filter(r, s)
    pk = (L == ndi.maximum_filter(L, size=3)) & (L >= p.k_snr * sigL) & (G >= p.k_contrast * sig)
    if p.abs_floor > 0:
        pk &= ndi.gaussian_filter(img.astype(np.float32), s) > p.abs_floor
    if exclude is not None:
        pk &= ~exclude
    ys, xs = np.nonzero(pk)
    H, W = L.shape
    dx = np.zeros(len(xs)); dy = np.zeros(len(xs))
    ok = (xs > 0) & (xs < W - 1) & (ys > 0) & (ys < H - 1)
    x, y = xs[ok], ys[ok]
    gx = (L[y, x + 1] - L[y, x - 1]) / 2; gxx = L[y, x + 1] - 2 * L[y, x] + L[y, x - 1]
    gy = (L[y + 1, x] - L[y - 1, x]) / 2; gyy = L[y + 1, x] - 2 * L[y, x] + L[y - 1, x]
    dx[ok] = np.clip(-gx / np.where(gxx == 0, -1, gxx), -0.5, 0.5)
    dy[ok] = np.clip(-gy / np.where(gyy == 0, -1, gyy), -0.5, 0.5)
    df = pd.DataFrame({"FRAME": frame, "POSITION_X": xs + dx, "POSITION_Y": ys + dy, "AREA": np.pi * p.log_radius ** 2,
                       "QUALITY": L[ys, xs], "SNR": L[ys, xs] / sigL, "CONTRAST": G[ys, xs] / sig,
                       "BG": B[ys, xs], "SIGMA": sig})
    return df, (B, r, sig)


def cluster_labels(r: np.ndarray, p: RelParams):
    lab, n = ndi.label(r > p.cluster_delta, structure=ST4)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    big = np.nonzero(sizes >= p.cluster_min_area)[0]
    big = big[big > 0]
    lut = np.zeros(n + 1, np.uint16); lut[big] = np.arange(1, len(big) + 1)
    return lut[lab], lab, big, sizes


# ------------------------------------------------------------------ two-level with relative cutoffs
def detect_frame_two_level(img: np.ndarray, frame: int, p: RelParams):
    """Same outputs as exp 10's two_level.detect_frame, but with relative cutoffs."""
    from two_level import tm_polygon
    B, r, sig = frame_stats(img, p)
    cl, lab, big, sizes = cluster_labels(r, p)
    rows = []
    objs = ndi.find_objects(lab)
    for k, l in enumerate(big, start=1):
        sl = objs[l - 1]
        comp = lab[sl] == l
        poly = tm_polygon(comp, sl[1].start, sl[0].start)
        ys, xs = np.nonzero(comp)
        px, py = xs.mean() + sl[1].start, ys.mean() + sl[0].start
        if poly is None:
            X = Y = np.zeros(0); area, cx, cy = float(sizes[l]), px, py
        else:
            X, Y, area, cx, cy = poly
        rows.append((frame, k, cx, cy, area, int(sizes[l]), float(img[sl][comp].mean()), X.astype(np.float32), Y.astype(np.float32)))
    clusters = pd.DataFrame(rows, columns=["FRAME", "CL", "POSITION_X", "POSITION_Y", "AREA", "N_PIXELS",
                                           "MEAN_INTENSITY", "POLY_X", "POLY_Y"])
    excl = cl > 0
    if p.mask_margin > 0 and len(big):
        excl = ndi.binary_dilation(excl, structure=ST4, iterations=p.mask_margin)
    cells, _ = detect_cells(img, frame, p, exclude=excl)
    return cl, clusters, cells


def _worker_cells(args):
    img, frame, p = args
    return detect_cells(img, frame, p)[0]


def _worker_two_level(args):
    img, frame, p = args
    return detect_frame_two_level(img, frame, p)


def detect_movie_cells(movie, p: RelParams, n_jobs: int = 16, frames=None) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    frames = range(movie.shape[0]) if frames is None else frames
    with ProcessPoolExecutor(n_jobs) as ex:
        dfs = list(ex.map(_worker_cells, ((np.asarray(movie[f]), f, p) for f in frames), chunksize=8))
    df = pd.concat(dfs, ignore_index=True)
    df.insert(0, "ID", np.arange(len(df), dtype=np.int64))
    df["RADIUS"] = p.log_radius
    return df


def run_two_level(movie, p: RelParams, n_jobs: int = 16, log=print) -> dict:
    """exp 10's two-level pipeline with this module's relative detection (linking/events unchanged)."""
    import time
    from concurrent.futures import ProcessPoolExecutor
    from two_level import TwoLevelParams, cell_events, link_clusters, track_cells
    T = movie.shape[0]; t0 = time.time()
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_worker_two_level, ((np.asarray(movie[f]), f, p) for f in range(T)), chunksize=4))
    labels = np.stack([x[0] for x in res])
    clusters = pd.concat([x[1] for x in res], ignore_index=True)
    cells = pd.concat([x[2] for x in res], ignore_index=True)
    cells.insert(0, "ID", np.arange(len(cells), dtype=np.int64)); cells["RADIUS"] = p.log_radius
    log(f"  detect (relative): {len(clusters)} cluster objects, {len(cells)} cell spots in {time.time() - t0:.0f}s")
    tp = TwoLevelParams(cluster_min_area=p.cluster_min_area, mask_margin=p.mask_margin)
    clusters, cl_edges, cl_ev = link_clusters(labels, clusters, tp)
    cell_edges = track_cells(cells, tp, log)
    cells, c_ev = cell_events(cells, cell_edges, labels, clusters, tp)
    events = pd.concat([cl_ev.assign(CELL_SPOT_ID=-1), c_ev], ignore_index=True).sort_values(["FRAME", "EVENT"])
    span = clusters.groupby("CLUSTER_ID").FRAME.agg(lambda f: f.max() - f.min() + 1)
    persistent = set(span[span >= tp.persist_frames].index)
    clusters["PERSISTENT"] = clusters.CLUSTER_ID.isin(persistent)
    log("  events: " + ", ".join(f"{k} {v}" for k, v in events.EVENT.value_counts().items()))
    return {"labels": labels, "clusters": clusters, "cluster_edges": cl_edges, "cells": cells,
            "cell_edges": cell_edges, "events": events.reset_index(drop=True)}
