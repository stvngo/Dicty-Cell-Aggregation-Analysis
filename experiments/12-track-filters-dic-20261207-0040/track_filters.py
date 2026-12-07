"""Track-level filters and a DIC / brightfield cross-check (experiment 12).

Problem tackled (open problem 2 of 2026-12-06, and the flicker half of problem 3):
* background texture of the time-convolved movies becomes LONG-LIVED, STATIONARY "cells": 18% of Tracker A's tracks
  lasting >= 200 frames never move in 31_2 (median life 528 frames, 42% present from frame 0; 6% in Capture 4), at
  about half the brightness above background of moving tracks;
* FLICKER: tracks shorter than 5 frames are 43-48% of all tracks in 5_2 / 31_2, with LoG responses ~4x weaker than
  spots on long tracks.
Nothing so far could tell a real cell from texture on real data. The DIC stacks (5_1, 5_2, 31_2) and Capture 4's c1
channel are brightfield-like images (dark cells on a bright field), acquired with the fluorescence and registered to
it (texture-fluorescence correlation peaks at zero shift: r = 0.51 for 31_2, 0.45 for 5_1). They give an
INDEPENDENT test: does a tracked spot sit on a dark object?

This module computes, per spot, a brightfield darkness score and, per track, its features (duration, mean LoG
quality / SNR, net displacement, spread, DIC support), then applies candidate filters and FLAGS stationary tracks.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class DICParams:
    smooth: float = 1.5          # px, Gaussian before sampling (cells are 3-6 px)
    bg_block: int = 4
    bg_window: int = 16          # blocks (64 px) for the brightfield background (a high percentile: field is bright)
    bg_percentile: float = 80.0
    window: int = 2              # sample the darkest value within +-window px of the spot
    frames: int = 25             # average the score over t-25..t+25: the fluorescence is a 51-frame average (exp 03), so a
                                 # moving cell sits at its time-averaged position (first pass with +-2 frames: moving cells
                                 # looked unsupported because the instantaneous DIC cell had moved away)

    def to_dict(self):
        return asdict(self)


def dic_score_frame(img: np.ndarray, p: DICParams):
    """Darkness map in units of the field's noise: (local bright background - smoothed image) / sigma."""
    f = ndi.gaussian_filter(img.astype(np.float32), p.smooth)
    H, W = f.shape; b = p.bg_block
    small = f[: H // b * b, : W // b * b].reshape(H // b, b, W // b, b).mean(axis=(1, 3))
    hi = ndi.percentile_filter(small, p.bg_percentile, size=p.bg_window, mode="reflect")
    hi = ndi.gaussian_filter(hi, p.bg_window / 4)
    Bg = ndi.zoom(hi, (H / hi.shape[0], W / hi.shape[1]), order=1)[:H, :W]
    d = Bg - f
    sig = max(float(np.percentile(d, 50) - np.percentile(d, 15.87)), 1e-3)  # lower tail = bright-field noise
    dark = d / sig
    return ndi.maximum_filter(dark, size=2 * p.window + 1)


def _score_chunk(args):
    path_name, frames, spots_by_frame, p = args
    from dictytrack.io import load_movie
    mv = load_movie(path_name)
    T = mv.shape[0]
    out = []
    for f in frames:
        s = spots_by_frame.get(f)
        if s is None or len(s) == 0:
            continue
        acc = None; n = 0
        for g in range(max(0, f - p.frames), min(T, f + p.frames + 1)):
            m = dic_score_frame(np.asarray(mv[g]), p); acc = m if acc is None else acc + m; n += 1
        acc /= n
        xi = np.clip(np.round(s[:, 1]).astype(int), 0, acc.shape[1] - 1); yi = np.clip(np.round(s[:, 2]).astype(int), 0, acc.shape[0] - 1)
        out.append(np.c_[s[:, 0], acc[yi, xi]])
    return np.vstack(out) if out else np.zeros((0, 2))


def dic_scores(spots: pd.DataFrame, bf_movie: str, p: DICParams, frames=None, n_jobs: int = 12) -> pd.Series:
    """Brightfield darkness score for every spot in `frames` (default: all). Returns Series indexed by spot ID."""
    from concurrent.futures import ProcessPoolExecutor
    if frames is not None:
        spots = spots[spots.FRAME.isin(frames)]
    by = {f: g[["ID", "POSITION_X", "POSITION_Y"]].to_numpy() for f, g in spots.groupby("FRAME")}
    fr = sorted(by)
    chunks = [fr[i::n_jobs] for i in range(n_jobs)]
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_score_chunk, [(bf_movie, c, {f: by[f] for f in c}, p) for c in chunks]))
    a = np.vstack(res)
    return pd.Series(a[:, 1], index=a[:, 0].astype(np.int64), name="DIC_DARK")


def null_scores(bf_movie: str, fl_spots: pd.DataFrame, p: DICParams, frames, n_per_frame: int = 200, min_dist: float = 8.0, seed: int = 0):
    """Darkness at random points at least `min_dist` px from any detected spot (the 'no cell' null)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    rows = []
    for f in frames:
        s = fl_spots[fl_spots.FRAME == f][["POSITION_X", "POSITION_Y"]].to_numpy()
        pts = rng.uniform(8, 504, size=(n_per_frame * 3, 2))
        if len(s):
            d, _ = cKDTree(s).query(pts); pts = pts[d >= min_dist]
        pts = pts[:n_per_frame]
        rows.append(pd.DataFrame({"ID": -1 - np.arange(len(pts)) - f * 10000, "FRAME": f, "POSITION_X": pts[:, 0], "POSITION_Y": pts[:, 1]}))
    pts = pd.concat(rows, ignore_index=True)
    sc = dic_scores(pts, bf_movie, p, n_jobs=12)
    return pts.assign(DIC=sc.reindex(pts.ID).to_numpy())[["FRAME", "DIC"]]


def track_table(spots: pd.DataFrame, edges: pd.DataFrame, value_cols=("QUALITY",)) -> pd.DataFrame:
    """Per-track features; track = connected component of the link graph (linked spots only)."""
    idx = pd.Index(spots.ID)
    a, b = idx.get_indexer(edges.SPOT_SOURCE_ID), idx.get_indexer(edges.SPOT_TARGET_ID)
    ok = (a >= 0) & (b >= 0); a, b = a[ok], b[ok]
    n = len(idx)
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    linked = np.zeros(n, bool); linked[a] = True; linked[b] = True
    s = spots.assign(TRACK=lab)[linked].sort_values(["TRACK", "FRAME"])
    g = s.groupby("TRACK")
    t = pd.DataFrame({"f0": g.FRAME.min(), "f1": g.FRAME.max(), "n": g.size(),
                      "xa": g.POSITION_X.first(), "ya": g.POSITION_Y.first(), "xb": g.POSITION_X.last(), "yb": g.POSITION_Y.last(),
                      "sx": g.POSITION_X.std(), "sy": g.POSITION_Y.std()})
    for c in value_cols:
        if c in s:
            t[f"mean_{c}"] = g[c].mean()
    t["dur"] = t.f1 - t.f0 + 1
    t["net"] = np.hypot(t.xb - t.xa, t.yb - t.ya)
    t["spread"] = np.hypot(t.sx.fillna(0), t.sy.fillna(0))
    t["stationary"] = (t.dur >= 200) & (t.net < 3) & (t.spread < 1.5)
    return t.drop(columns=["sx", "sy"]), s[["ID", "TRACK"]]
