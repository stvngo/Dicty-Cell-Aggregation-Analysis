"""Compute every derived table of the tracker comparison (small aggregates only) into data/.

Usage:  ../../.venv/bin/python compute.py [tracker ...] [--jobs 4]
(default: every tracker in registry.REGISTRY). One process per tracker; each writes data/<name>/*.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from registry import HERE, N_FRAMES, REGISTRY, load

UM_PER_PX = 3.731309
SEC_PER_FRAME = 15.0
WAVE = np.array([-0.875, -0.485]); WAVE = WAVE / np.linalg.norm(WAVE)   # math coords (y up), points down-left
DT_LONG = 5                     # frames, mentor's suggestion
TBIN = 50                       # frames per time bin
COS_EDGES = np.linspace(-1, 1, 41)
EXTREME = 0.95                  # |cos| threshold of the "early -1 peak" diagnostic
WINDOWS = {"0-700": (0, 700), "750-1600": (750, 1600), "1600-4000": (1600, 4000), "all": (0, N_FRAMES)}
MSD_LAGS = np.unique(np.round(np.logspace(0, np.log10(2000), 48)).astype(int))
SPEED_EDGES = np.logspace(-3, 1.5, 61)          # um/min
ANGLE_EDGES = np.linspace(-np.pi, np.pi, 73)     # 5 deg bins, math convention (y up)
DATA = HERE / "data"


# ----------------------------------------------------------------------------------------------- graph helpers
def chains(spots: pd.DataFrame, edges: pd.DataFrame) -> np.ndarray:
    """Linear-tracklet label per spot (row order of `spots`): maximal chains whose interior nodes have in = out = 1.
    Merges/splits terminate chains, so a chain is a single object path (same definition as exp 08)."""
    indeg = edges.SPOT_TARGET_ID.value_counts(); outdeg = edges.SPOT_SOURCE_ID.value_counts()
    keep = (outdeg.reindex(edges.SPOT_SOURCE_ID).to_numpy() == 1) & (indeg.reindex(edges.SPOT_TARGET_ID).to_numpy() == 1)
    idx = pd.Index(spots.ID)
    a, b = idx.get_indexer(edges.SPOT_SOURCE_ID[keep]), idx.get_indexer(edges.SPOT_TARGET_ID[keep])
    n = len(idx)
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    return lab


def velocities_per_edge(spots, edges) -> pd.DataFrame:
    s = spots.set_index("ID")
    a, b = s.loc[edges.SPOT_SOURCE_ID], s.loc[edges.SPOT_TARGET_ID]
    dt = b.FRAME.to_numpy() - a.FRAME.to_numpy()
    dx = b.POSITION_X.to_numpy() - a.POSITION_X.to_numpy()
    dy = -(b.POSITION_Y.to_numpy() - a.POSITION_Y.to_numpy())          # image y-down -> math y-up
    return _kin(a.FRAME.to_numpy() + dt / 2, dt, dx, dy, a.AREA.to_numpy())


def velocities_dt(spots, lab, dt=DT_LONG) -> pd.DataFrame:
    """Displacement between a spot and the spot of the SAME linear chain exactly `dt` frames later."""
    o = np.lexsort((spots.FRAME.to_numpy(), lab))
    f = spots.FRAME.to_numpy()[o]; L = lab[o]
    x = spots.POSITION_X.to_numpy()[o]; y = spots.POSITION_Y.to_numpy()[o]; ar = spots.AREA.to_numpy()[o]
    i, j = _pairs_at_lag(L, f, dt)
    return _kin(f[i] + dt / 2, np.full(len(i), dt), x[j] - x[i], -(y[j] - y[i]), ar[i])


def _pairs_at_lag(L, f, lag):
    """Indices (i, j) into arrays sorted by (L, f) with L[j] == L[i] and f[j] == f[i] + lag."""
    key = L.astype(np.int64) * 8192 + f
    want = key + lag
    j = np.searchsorted(key, want)
    j = np.minimum(j, len(key) - 1)
    ok = key[j] == want
    return np.nonzero(ok)[0], j[ok]


def _kin(tmid, dt, dx, dy, area) -> pd.DataFrame:
    d = np.hypot(dx, dy)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.where(d > 0, (dx * WAVE[0] + dy * WAVE[1]) / d, np.nan)
        ang = np.where(d > 0, np.arctan2(dy, dx), np.nan)
    v = UM_PER_PX / (SEC_PER_FRAME * dt)                                   # px per dt -> um/s
    return pd.DataFrame({"t": tmid, "dt": dt, "vx": dx * v, "vy": dy * v, "speed_um_min": d * v * 60,
                         "cos": cos, "angle": ang, "zero": d == 0, "area": area})


# ----------------------------------------------------------------------------------------------- aggregates
def bin_cosine(k: pd.DataFrame) -> pd.DataFrame:
    k = k.assign(bin=(np.floor(k.t / TBIN) * TBIN).astype(int))
    g = k.groupby("bin")
    out = pd.DataFrame({
        "n": g.size(), "n_zero": g.zero.sum(),
        "mean_cos": g.cos.mean(), "sd_cos": g.cos.std(), "n_cos": g.cos.count(),
        "p_cos_lt_m095": g.cos.apply(lambda c: np.mean(c.dropna() < -EXTREME) if c.notna().any() else np.nan),
        "p_cos_gt_095": g.cos.apply(lambda c: np.mean(c.dropna() > EXTREME) if c.notna().any() else np.nan),
        "median_speed_um_min": g.speed_um_min.median(), "mean_speed_um_min": g.speed_um_min.mean(),
        "mean_vx_um_s": g.vx.mean(), "mean_vy_um_s": g.vy.mean(),
    }).reset_index()
    out["sem_cos"] = out.sd_cos / np.sqrt(out.n_cos)
    out["frac_zero"] = out.n_zero / out.n
    return out


def hist2d(k: pd.DataFrame) -> np.ndarray:
    t_edges = np.arange(0, N_FRAMES + TBIN, TBIN)
    m = k.cos.notna()
    H, _, _ = np.histogram2d(k.t[m], k.cos[m], bins=[t_edges, COS_EDGES])
    return H


def window_hists(k: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sp, an = [], []
    for w, (a, b) in WINDOWS.items():
        kk = k[(k.t >= a) & (k.t < b)]
        h, _ = np.histogram(kk.speed_um_min[~kk.zero], bins=SPEED_EDGES)
        sp.append(pd.DataFrame({"window": w, "lo": SPEED_EDGES[:-1], "hi": SPEED_EDGES[1:], "count": h,
                                "n_zero": int(kk.zero.sum()), "n": len(kk)}))
        h, _ = np.histogram(kk.angle.dropna(), bins=ANGLE_EDGES)
        an.append(pd.DataFrame({"window": w, "lo": ANGLE_EDGES[:-1], "hi": ANGLE_EDGES[1:], "count": h}))
    for w, (a, b) in {"0-300": (0, 300)}.items():
        kk = k[(k.t >= a) & (k.t < b)]
        h, _ = np.histogram(kk.angle.dropna(), bins=ANGLE_EDGES)
        an.append(pd.DataFrame({"window": w, "lo": ANGLE_EDGES[:-1], "hi": ANGLE_EDGES[1:], "count": h}))
    return pd.concat(sp), pd.concat(an)


def msd_tables(spots, lab) -> tuple[pd.DataFrame, pd.DataFrame]:
    o = np.lexsort((spots.FRAME.to_numpy(), lab))
    f = spots.FRAME.to_numpy()[o]; L = lab[o]
    x = spots.POSITION_X.to_numpy()[o] * UM_PER_PX; y = spots.POSITION_Y.to_numpy()[o] * UM_PER_PX
    # (1) track-relative MSD, as edge-features-3 cell 109/113: r(t) - r(start of the chain), averaged over chains
    first = np.r_[True, L[1:] != L[:-1]]
    start_idx = np.maximum.accumulate(np.where(first, np.arange(len(L)), 0))
    lag = f - f[start_idx]
    sd = (x - x[start_idx]) ** 2 + (y - y[start_idx]) ** 2
    m = lag > 0
    tr = pd.DataFrame({"lag": lag[m], "sd": sd[m]}).groupby("lag").sd.agg(["mean", "count"]).reset_index()
    # (2) time-averaged lag MSD over all pairs of the same chain at exact lag, per time window (both ends inside)
    rows = []
    for lg in MSD_LAGS:
        i, j = _pairs_at_lag(L, f, lg)
        if not len(i):
            continue
        d2 = (x[j] - x[i]) ** 2 + (y[j] - y[i]) ** 2
        for w, (a, b) in WINDOWS.items():
            mm = (f[i] >= a) & (f[j] < b)
            if mm.any():
                rows.append({"lag": int(lg), "window": w, "mean": float(d2[mm].mean()),
                             "median": float(np.median(d2[mm])), "count": int(mm.sum()),
                             "n_chains": int(len(np.unique(L[i][mm])))})
    return tr, pd.DataFrame(rows)


def nn_and_counts(spots, subsets: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, nnrows = [], []
    for sub, mask in subsets.items():
        s = spots[mask]
        for fr, g in s.groupby("FRAME"):
            n = len(g)
            rows.append((sub, fr, n))
            if n >= 2:
                xy = g[["POSITION_X", "POSITION_Y"]].to_numpy() * UM_PER_PX
                d, _ = cKDTree(xy).query(xy, k=2)
                nn = d[:, 1]
                nnrows.append((sub, fr, n, nn.mean(), np.median(nn), nn.std(), np.percentile(nn, 25), np.percentile(nn, 75)))
    counts = pd.DataFrame(rows, columns=["subset", "frame", "n"])
    nn = pd.DataFrame(nnrows, columns=["subset", "frame", "n", "mean_um", "median_um", "sd_um", "q25_um", "q75_um"])
    return nn, counts


def subsets_for(name: str, level: str, spots: pd.DataFrame) -> dict[str, np.ndarray]:
    a = spots.AREA.to_numpy()
    allm = np.ones(len(spots), bool)
    if name in ("trackmate", "replica"):
        return {"all": allm, "area>=300": a >= 300, "area>=1000": a >= 1000}
    if name == "B":
        return {"all": allm, "area>=1000": a >= 1000, "log_cells": a < 1000}
    return {"all": allm}


# ----------------------------------------------------------------------------------------------- driver
def run(name: str) -> dict:
    t0 = time.time()
    out = DATA / name
    out.mkdir(parents=True, exist_ok=True)
    tr = load(name)
    s, e = tr.spots, tr.edges
    lab = chains(s, e)
    ke = velocities_per_edge(s, e)
    k5 = velocities_dt(s, lab, DT_LONG)
    summ = {"name": name, "level": tr.level, **{k: v for k, v in tr.meta.items() if k != "name"},
            "n_spots": int(len(s)), "n_edges": int(len(e)), "n_chains_ge2": int((np.bincount(lab) >= 2).sum()),
            "n_dt5_pairs": int(len(k5))}
    for mode, k in [("edge", ke), ("dt5", k5)]:
        b = bin_cosine(k); b.insert(0, "mode", mode); b.to_csv(out / f"cosine_bins_{mode}.csv", index=False)
        np.save(out / f"hist2d_{mode}.npy", hist2d(k))
        sp, an = window_hists(k)
        sp.to_csv(out / f"speed_hist_{mode}.csv", index=False); an.to_csv(out / f"angle_hist_{mode}.csv", index=False)
        early = k[k.t < 300]
        summ[mode] = {
            "n": int(len(k)), "frac_zero": float(k.zero.mean()),
            "frac_gap_gt1": float((k.dt > 1).mean()) if mode == "edge" else 0.0,
            "early_0_300": {"n_nonzero": int(early.cos.notna().sum()),
                            "p_cos_lt_m095": float((early.cos < -EXTREME).sum() / early.cos.notna().sum()),
                            "p_cos_gt_095": float((early.cos > EXTREME).sum() / early.cos.notna().sum()),
                            "mean_cos": float(early.cos.mean())},
            "median_speed_um_min_by_window": {w: float(k.speed_um_min[(k.t >= a) & (k.t < b)].median())
                                              for w, (a, b) in WINDOWS.items()},
        }
    msd_tr, msd_lag = msd_tables(s, lab)
    msd_tr.to_csv(out / "msd_track_relative.csv", index=False)
    msd_lag.to_csv(out / "msd_lag_windows.csv", index=False)
    nn, counts = nn_and_counts(s, subsets_for(name, tr.level, s))
    nn.to_csv(out / "nn_per_frame.csv", index=False); counts.to_csv(out / "counts_per_frame.csv", index=False)
    summ["runtime_s"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(f"[{name}] done in {summ['runtime_s']} s", flush=True)
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("trackers", nargs="*", default=list(REGISTRY))
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    with Pool(a.jobs) as p:
        p.map(run, a.trackers)
