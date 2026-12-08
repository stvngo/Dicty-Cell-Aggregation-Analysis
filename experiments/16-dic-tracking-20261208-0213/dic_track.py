"""Two-level tracking on the brightfield (DIC) channel -- experiment 16 (library).

Level 1, clusters: connected regions of the smoothed DIC darkness map (exp 14's `darkness`: local bright background
minus image, in noise units) above `cl_k`, at least `cl_min_area` px, outside the exclusion masks. Each is ONE object
with a TrackMate-identical contour (exp 10's `tm_polygon`), linked by mask overlap (exp 10's `link_clusters`).
Level 2, cells: exp 14's multi-scale, sub-pixel DIC detector, minus detections inside the exclusion masks or within
`mask_margin` px of a cluster; linked with the AKT port + gap closing; JOIN / LEAVE events (exp 10's `cell_events`).
Exclusion masks (masks/<movie>.npz, see masks.py): the dark dish edge and, in 31_2, the foreign needle / crystal
structures. The global dimming of the DIC movies needs no correction: the detector is scale-invariant and the relative
temporal noise does not grow as the light dims (diagnose.py, dimming_test.py).
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "14-brightfield-detection-20261207-0225"))
sys.path.insert(0, str(HERE.parent / "10-two-level-tracker-20261206-0414"))
from brightfield_detect import BFParams, darkness, detect_frame_multiscale  # noqa: E402
import two_level as TL  # noqa: E402

ST4 = ndi.generate_binary_structure(2, 1)


@dataclass
class DICParams:
    radii: tuple = (2.0, 2.5, 3.0, 3.5, 4.0)
    k_snr: float = 2.5
    k_dark: float = 1.5
    t_avg: int = 1
    noise: str = "combined"     # "combined" = spatial detections UNION temporal detections with rel. contrast >= rel_dark_min |
                                # "spatial" = exp 14 (noise from the image's own lower tail; inflated by crowding) |
                                # "temporal" = noise from frame t+1 minus frame t-1 (crowding-proof, blind to static texture) |
                                # "hybrid" = max(temporal noise, spatial noise of BACKGROUND pixels only), see detect_cells
    bg_excl_k: float = 3.0      # hybrid: pixels darker than this (temporal units, 1 px smoothing) are "not background"
    bg_excl_dilate: int = 4     # hybrid: ... dilated by this many px (removes cells and their DIC halos)
    floor_vs_field: bool = True  # apply rel_dark_min to contrast vs the field's bright level (FIELD_DARK), not vs local bg
    local_noise: bool = True    # temporal noise as a local map (64 px blocks) instead of one number per frame
    rel_dark_min: float = 0.08  # floor on relative contrast (background - cell) / background for TEMPORAL-unit detections
                                # (used by "temporal" and "combined"; rel_contrast.py: extra detections in dense frames have
                                # median 0.085-0.15, those on sparse late background 0.035-0.05)
    cl_smooth: float = 1.5      # px, Gaussian smoothing of the darkness map before cluster segmentation
    cl_k: float = 6.0           # darkness (noise units) defining cluster pixels
    cl_min_area: int = 150      # px; ~5 cells
    mask_margin: int = 2
    overlap_min: float = 0.2
    join_dist: float = 4.0
    join_lookahead: int = 3
    persist_frames: int = 20
    fov_margin: float = 3.0
    akt_gap_max_distance: float = 5.0
    akt_merge_split_distance: float = 3.0

    def bf(self):
        return BFParams(radii=self.radii, k_snr=self.k_snr, k_dark=self.k_dark, t_avg=self.t_avg)

    def tl(self):
        return TL.TwoLevelParams(cluster_min_area=self.cl_min_area, mask_margin=self.mask_margin, overlap_min=self.overlap_min,
                                 join_dist=self.join_dist, join_lookahead=self.join_lookahead, persist_frames=self.persist_frames,
                                 fov_margin=self.fov_margin, akt_gap_max_distance=self.akt_gap_max_distance,
                                 akt_merge_split_distance=self.akt_merge_split_distance)

    def to_dict(self):
        return asdict(self)


def load_exclude(movie_dic: str) -> np.ndarray:
    return np.load(HERE / "masks" / f"{movie_dic}.npz")["exclude"]


def _robust_sigma(x):
    x = x.ravel(); return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def detect_cells(stack: np.ndarray, frame: int, p: DICParams) -> pd.DataFrame:
    """Exp 14's multi-scale sub-pixel detector, with a choice of noise unit (p.noise)."""
    if p.noise == "spatial":
        return detect_frame_multiscale(stack, frame, p.bf())
    if p.noise == "combined":
        from dataclasses import replace
        from scipy.spatial import cKDTree
        a = detect_frame_multiscale(stack, frame, p.bf()).assign(RULE="spatial")
        t = detect_cells(stack, frame, replace(p, noise="temporal")).assign(RULE="temporal")
        if len(a) and len(t):
            dd, _ = cKDTree(a[["POSITION_X", "POSITION_Y"]].to_numpy()).query(t[["POSITION_X", "POSITION_Y"]].to_numpy())
            t = t[dd > 2.0]
        return pd.concat([a, t], ignore_index=True)
    import math
    from scipy.spatial import cKDTree
    b = p.bf(); st = stack.astype(np.float32); img = st.mean(axis=0)
    f = ndi.gaussian_filter(img, b.smooth)
    H, W = f.shape; k = b.bg_block
    small = f[: H // k * k, : W // k * k].reshape(H // k, k, W // k, k).mean(axis=(1, 3))
    hi = ndi.gaussian_filter(ndi.percentile_filter(small, b.bg_percentile, size=b.bg_window, mode="reflect"), b.bg_window / 4)
    Bg = ndi.zoom(hi, (H / hi.shape[0], W / hi.shape[1]), order=1)[:H, :W]
    # noise image with the statistics of a t_avg-averaged frame: (f[t+1] - f[t-1]) / sqrt(2) / sqrt(n_frames)
    nz = ndi.gaussian_filter((st[-1] - st[0]) / math.sqrt(2) / math.sqrt(len(st)), b.smooth) if len(st) > 1 else None
    sig = _robust_sigma(nz) if nz is not None else _robust_sigma(f - ndi.gaussian_filter(f, 2))
    if p.local_noise and nz is not None:
        # local noise map: robust sigma (1.4826 x median |noise|) in 64 px blocks, smoothed -- the dim periphery of the
        # field (vignetting) has a different noise level from the bright centre
        a = np.abs(nz[: H // 16 * 16, : W // 16 * 16]).reshape(H // 16, 16, W // 16, 16)
        blk = 1.4826 * np.median(a.transpose(0, 2, 1, 3).reshape(H // 16, W // 16, -1), axis=2)
        blk = ndi.gaussian_filter(ndi.median_filter(blk, size=4), 2.0)
        sig = np.maximum(ndi.zoom(blk, (H / blk.shape[0], W / blk.shape[1]), order=1)[:H, :W], 1e-6)
    bgpix = None
    if p.noise == "hybrid":
        # Spatial noise of BACKGROUND pixels, by fixed-point iteration from above: start from the spread of all pixels
        # (inflated by cells), exclude pixels darker than bg_excl_k x sigma (dilated: cells + DIC halos), re-estimate on
        # the rest, repeat. Sparse frames: converges to the static pixel grain (which the frame difference cancels, so
        # the temporal noise alone underestimates it). Crowded frames: the cells are excluded, so it falls to the
        # fluctuation of the gaps. Never below the temporal noise.
        # (A first version thresholded at 3 x temporal noise directly; in sparse frames almost every pixel of grain
        # exceeded that, the background set fell below 5% and it fell back to the temporal noise -- superseded.)
        sig_t = sig; D0 = Bg - f; Ds = ndi.gaussian_filter(D0, 1.0)
        sig = max(sig_t, _robust_sigma(D0))
        for _ in range(6):
            bgpix = ~ndi.binary_dilation(Ds > p.bg_excl_k * sig, iterations=p.bg_excl_dilate)
            if bgpix.mean() < 0.02:
                break
            new = max(sig_t, _robust_sigma(D0[bgpix]))
            if abs(new - sig) < 0.01 * sig:
                sig = new; break
            sig = new
    d = (Bg - f) / sig; dn = nz / sig if nz is not None else None
    S, Gs = [], []
    for r in b.radii:
        s_ = r / math.sqrt(2)
        L = -ndi.gaussian_laplace(d, s_) * s_ * s_
        sl = _robust_sigma(-ndi.gaussian_laplace(dn, s_) * s_ * s_) if dn is not None else _robust_sigma(L)
        if bgpix is not None:
            sl = max(sl, _robust_sigma(L[bgpix]))
        S.append(L / sl); Gs.append(ndi.gaussian_filter(d, s_))
    S = np.stack(S); Gs = np.stack(Gs)
    pk = (S == ndi.maximum_filter(S, size=(3, 3, 3), mode="nearest")) & (S >= b.k_snr) & (Gs >= b.k_dark)
    ks, ys, xs = np.nonzero(pk)
    dx = np.zeros(len(xs)); dy = np.zeros(len(xs))
    ok = (xs > 0) & (xs < W - 1) & (ys > 0) & (ys < H - 1)
    k_, y_, x_ = ks[ok], ys[ok], xs[ok]
    gx = (S[k_, y_, x_ + 1] - S[k_, y_, x_ - 1]) / 2; gxx = S[k_, y_, x_ + 1] - 2 * S[k_, y_, x_] + S[k_, y_, x_ - 1]
    gy = (S[k_, y_ + 1, x_] - S[k_, y_ - 1, x_]) / 2; gyy = S[k_, y_ + 1, x_] - 2 * S[k_, y_, x_] + S[k_, y_ - 1, x_]
    dx[ok] = np.clip(-gx / np.where(gxx == 0, -1, gxx), -0.5, 0.5); dy[ok] = np.clip(-gy / np.where(gyy == 0, -1, gyy), -0.5, 0.5)
    df = pd.DataFrame({"FRAME": frame, "POSITION_X": xs + dx, "POSITION_Y": ys + dy, "SNR": S[ks, ys, xs], "DARK": Gs[ks, ys, xs],
                       "REL_DARK": Gs[ks, ys, xs] * (sig[ys, xs] if np.ndim(sig) else sig) / Bg[ys, xs],
                       # contrast against the BRIGHT level of the field (90th pct of the background map): in the dim,
                       # vignetted periphery faint additive structure has a large REL_DARK; this measure does not
                       "FIELD_DARK": Gs[ks, ys, xs] * (sig[ys, xs] if np.ndim(sig) else sig) / np.percentile(Bg, 90),   # (local background - cell) / local background
                       "RADIUS": np.asarray(b.radii, float)[ks]}).sort_values("SNR", ascending=False)
    if len(df):
        xy = df[["POSITION_X", "POSITION_Y"]].to_numpy(); keep = np.ones(len(df), bool)
        for i, nb in enumerate(cKDTree(xy).query_ball_point(xy, r=2.0)):
            if keep[i]:
                for j in nb:
                    if j > i: keep[j] = False
        df = df[keep]
    df["QUALITY"] = df.SNR; df["AREA"] = np.pi * df.RADIUS ** 2
    if p.rel_dark_min > 0 and p.noise == "temporal":
        df = df[(df.FIELD_DARK if p.floor_vs_field else df.REL_DARK) >= p.rel_dark_min]
    return df.reset_index(drop=True)


def detect_frame(stack: np.ndarray, frame: int, p: DICParams, exclude: np.ndarray):
    """stack: DIC frames frame-t_avg .. frame+t_avg. Returns (cluster label image, clusters, cells)."""
    img = np.mean(stack.astype(np.float32), axis=0)
    d = ndi.gaussian_filter(darkness(img, p.bf()), p.cl_smooth)
    lab, n = ndi.label((d > p.cl_k) & ~exclude, structure=ST4)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    big = np.nonzero(sizes >= p.cl_min_area)[0]; big = big[big > 0]
    lut = np.zeros(n + 1, np.uint16); lut[big] = np.arange(1, len(big) + 1)
    cl = lut[lab]
    rows = []; objs = ndi.find_objects(lab)
    for k, l in enumerate(big, start=1):
        sl = objs[l - 1]; comp = lab[sl] == l
        poly = TL.tm_polygon(comp, sl[1].start, sl[0].start)
        ys, xs = np.nonzero(comp)
        if poly is None:
            X = Y = np.zeros(0); area, cx, cy = float(sizes[l]), xs.mean() + sl[1].start, ys.mean() + sl[0].start
        else:
            X, Y, area, cx, cy = poly
        rows.append((frame, k, cx, cy, area, int(sizes[l]), float(d[sl][comp].mean()), X.astype(np.float32), Y.astype(np.float32)))
    clusters = pd.DataFrame(rows, columns=["FRAME", "CL", "POSITION_X", "POSITION_Y", "AREA", "N_PIXELS", "MEAN_INTENSITY", "POLY_X", "POLY_Y"])
    excl = cl > 0
    if p.mask_margin > 0 and len(big):
        excl = ndi.binary_dilation(excl, structure=ST4, iterations=p.mask_margin)
    excl = excl | exclude
    cells = detect_cells(stack, frame, p)
    if len(cells):
        xi = np.clip(np.round(cells.POSITION_X).astype(int), 0, img.shape[1] - 1)
        yi = np.clip(np.round(cells.POSITION_Y).astype(int), 0, img.shape[0] - 1)
        cells = cells[~excl[yi, xi]].reset_index(drop=True)
    return cl, clusters, cells


def _worker(args):
    name, frames, p, exclude = args
    from dictytrack.io import load_movie
    mv = load_movie(name); T = mv.shape[0]
    out = []
    for f in frames:
        lo, hi = max(0, f - p.t_avg), min(T, f + p.t_avg + 1)
        out.append((f, *detect_frame(np.asarray(mv[lo:hi]), f, p, exclude)))
    return out


def detect_movie(name: str, p: DICParams, n_jobs: int = 14, log=print):
    from concurrent.futures import ProcessPoolExecutor
    from dictytrack.io import load_movie
    T = load_movie(name).shape[0]; exclude = load_exclude(name)
    chunks = [list(range(i, min(i + 50, T))) for i in range(0, T, 50)]
    res = []
    with ProcessPoolExecutor(n_jobs) as ex:
        for r in ex.map(_worker, [(name, c, p, exclude) for c in chunks]):
            res += r
    res.sort(key=lambda r: r[0])
    labels = np.stack([r[1] for r in res])
    clusters = pd.concat([r[2] for r in res], ignore_index=True)
    cells = pd.concat([r[3] for r in res], ignore_index=True)
    cells.insert(0, "ID", np.arange(len(cells), dtype=np.int64))
    log(f"  detect: {len(clusters)} cluster objects, {len(cells)} cell spots")
    return labels, clusters, cells


def run(name: str, p: DICParams, n_jobs: int = 14, log=print) -> dict:
    labels, clusters, cells = detect_movie(name, p, n_jobs, log)
    tp = p.tl()
    clusters, cl_edges, cl_ev = TL.link_clusters(labels, clusters, tp)
    log(f"  clusters: {clusters.CLUSTER_ID.nunique() if len(clusters) else 0} lineages, {len(cl_edges)} overlap links")
    cell_edges = TL.track_cells(cells, tp, log)
    cells, c_ev = TL.cell_events(cells, cell_edges, labels, clusters, tp)
    events = pd.concat([cl_ev.assign(CELL_SPOT_ID=-1), c_ev], ignore_index=True).sort_values(["FRAME", "EVENT"])
    span = clusters.groupby("CLUSTER_ID").FRAME.agg(lambda f: f.max() - f.min() + 1)
    persistent = set(span[span >= p.persist_frames].index)
    clusters["PERSISTENT"] = clusters.CLUSTER_ID.isin(persistent)
    cl_side = np.where(events.EVENT == "JOIN", events.TO, np.where(events.EVENT == "LEAVE", events.FROM,
                       np.where(events.EVENT.str.startswith("CLUSTER"), np.maximum(events.FROM, events.TO), -1)))
    events["CLUSTER_PERSISTENT"] = [bool(c in persistent) if c >= 0 else None for c in cl_side]
    log("  events: " + ", ".join(f"{k} {v}" for k, v in events.EVENT.value_counts().items()))
    return {"labels": labels, "clusters": clusters, "cluster_edges": cl_edges, "cells": cells, "cell_edges": cell_edges,
            "events": events.reset_index(drop=True)}
