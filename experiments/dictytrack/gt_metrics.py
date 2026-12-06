"""Score any tracker output against CELL-level ground truth (synthetic benchmarks, exp 03).

Inputs
------
gt     one row per (cell, frame): CELL_ID, FRAME, and the cell position (default columns
       X_OBS, Y_OBS = where the cell's blob is centred in the time-convolved movie). Optional
       columns used for splits: N_NEIGH (crowding), PEAK_SOLO / BRIGHTNESS (dimness), and
       X, Y (instantaneous position) for a second velocity reference.
spots  ID, FRAME, POSITION_X, POSITION_Y [, AREA]
edges  SPOT_SOURCE_ID, SPOT_TARGET_ID with the source earlier in time (forward time!).

Definitions
-----------
Coverage / assignment. A spot covers a cell at the same frame when their distance is
    d <= R_eff = max(r_match, sqrt(AREA / pi) + margin)      (r_match if there is no AREA)
i.e. the cell lies inside the spot's equivalent disc (grown by `margin`) or within r_match of
its centroid. One spot may cover many cells (a cluster). Each cell is ASSIGNED to the covering
spot with the smallest d / R_eff. Elongated blobs (streams) are approximated by their
equivalent disc, which under-counts coverage at the tips of long streams.

DET  recall    = fraction of (cell, frame) covered by some spot; split by dimness
                 (dim: `dim_col` < dim_thr, default PEAK_SOLO < 99, i.e. a cell that alone, with its
                 motion smear, would not pass TrackMate's threshold; dimI/brightI use the intrinsic
                 BRIGHTNESS of a static cell instead) and by crowding (clustered: N_NEIGH >= 1, i.e.
                 another cell's blob centre within 6 px, so the two blobs merge).
     precision = fraction of spots that cover >= 1 cell.
     cells_per_spot = mean number of cells assigned to a covering spot (cluster load).
LNK  cell-following link accuracy. For every cell and consecutive frames t -> t+1 where the cell
     is assigned at both frames (spots a, b): correct iff the tracker has the edge a -> b.
     If a and b are the same cluster's spots, a cluster edge counts as correct.
     LNK_acc        over those pairs (conditional on detection), split isolated/clustered
                    (crowding at t) and dim/bright;
     LNK_acc_gap    pairs separated by 2..max_gap frames with the cell unassigned in between:
                    correct iff b is reachable from a through forward edges;
     LNK_follow_all = correct consecutive pairs / ALL consecutive (cell, t->t+1) pairs in view
                    (detection failures count as failures);
     EDGE_P         fraction of tracker edges u -> v such that some cell is assigned to u and
                    to v (the edge follows at least one real cell). EDGE_P_tp: same over edges
                    whose two spots both cover cells.
TRJ  tracklets = maximal linear chains of the tracker graph (cut at merges and splits);
     trees = connected components (TrackMate "tracks").
     FOLLOW_tracklet = sum over cells of (frames assigned to the cell's majority tracklet) /
                    sum of cell lifetimes in view. Many cells may share a tracklet (clusters),
                    so this is a cell-side "fraction of lifetime followed without identity switch".
     SWITCH_per100  = tracklet changes between consecutive assigned frames per 100 such pairs.
     IDF1_tracklet  = strict one-to-one IDF1 (cells <-> tracklets, Hungarian), IDP over all spots.
                    One cluster tracklet can only be credited to one cell.
VEL  for lag k in vel_lags: from the cell's spot a at t, follow the tracker forward k frames
     (consecutive-frame edges; at a split take the nearest successor). Tracker velocity =
     (pos(t+k) - pos(t)) / k, truth = (obs(t+k) - obs(t)) / k of the same cell.
     VEL{k}_cov = fraction of (cell, t) with both; VEL{k}_err_med = median |v_trk - v_true| (px/frame);
     VEL{k}_speed_true / _trk = mean speeds; VEL{k}_speed_ratio_med = median |v_trk| / |v_true|
     (over pairs with |v_true| > 0.05). VEL{k}_err_med_raw compares to the instantaneous-position
     velocity (X, Y) instead, i.e. the real cell motion before time convolution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass
class GTParams:
    r_match: float = 3.0
    margin: float = 1.5
    x_col: str = "X_OBS"
    y_col: str = "Y_OBS"
    crowd_col: str = "N_NEIGH"
    crowd_min: int = 1
    dim_col: str = "PEAK_SOLO"
    dim_thr: float = 99.0
    dim_col2: str = "BRIGHTNESS"
    max_gap: int = 30
    vel_lags: tuple = (1, 5)
    k_candidates: int = 16

    def to_dict(self):
        return asdict(self)


# ------------------------------------------------------------------ assignment
def assign_cells(gt: pd.DataFrame, spots: pd.DataFrame, p: GTParams = GTParams()):
    """Returns (spot_of_row: int64 array aligned with gt rows (-1 = not covered),
    spot_tp: bool array aligned with spots rows (covers >= 1 cell))."""
    spots = spots.reset_index(drop=True)
    R = np.full(len(spots), p.r_match)
    if "AREA" in spots:
        R = np.maximum(p.r_match, np.sqrt(np.maximum(spots.AREA.to_numpy(float), 0) / np.pi) + p.margin)
    sid = spots.ID.to_numpy()
    out = np.full(len(gt), -1, np.int64)
    tp = np.zeros(len(spots), bool)
    sgroups = spots.groupby("FRAME").indices
    ggroups = gt.reset_index(drop=True).groupby("FRAME").indices
    gx = gt[p.x_col].to_numpy(float); gy = gt[p.y_col].to_numpy(float)
    sx = spots.POSITION_X.to_numpy(float); sy = spots.POSITION_Y.to_numpy(float)
    for f, gi in ggroups.items():
        si = sgroups.get(f)
        if si is None or len(si) == 0:
            continue
        k = min(p.k_candidates, len(si))
        tree = cKDTree(np.c_[sx[si], sy[si]])
        rmax = R[si].max()
        d, j = tree.query(np.c_[gx[gi], gy[gi]], k=k, distance_upper_bound=rmax + 1e-9)
        d = d.reshape(len(gi), k); j = j.reshape(len(gi), k)
        valid = j < len(si)
        jj = np.where(valid, j, 0)
        Rc = R[si][jj]
        cov = valid & (d <= Rc)
        score = np.where(cov, d / Rc, np.inf)
        best = score.argmin(1)
        has = np.isfinite(score[np.arange(len(gi)), best])
        out[gi[has]] = sid[si[jj[np.arange(len(gi)), best]]][has]
        tp[si[np.unique(jj[cov])]] = True
    return out, tp


# ------------------------------------------------------------------ graph helpers
def _labels(spot_ids: np.ndarray, edges: pd.DataFrame, linear_only: bool) -> pd.Series:
    idx = pd.Index(spot_ids)
    e = edges
    if linear_only and len(e):
        outdeg = e.SPOT_SOURCE_ID.value_counts(); indeg = e.SPOT_TARGET_ID.value_counts()
        keep = (outdeg.reindex(e.SPOT_SOURCE_ID).to_numpy() == 1) & (indeg.reindex(e.SPOT_TARGET_ID).to_numpy() == 1)
        e = e[keep]
    s = idx.get_indexer(e.SPOT_SOURCE_ID); t = idx.get_indexer(e.SPOT_TARGET_ID)
    ok = (s >= 0) & (t >= 0)
    n = len(idx)
    g = coo_matrix((np.ones(ok.sum()), (s[ok], t[ok])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return pd.Series(lab, index=idx)


def _reachable(a: int, b: int, fb: int, succ: dict, frame: dict) -> bool:
    """Is spot b (frame fb) reachable from spot a through forward edges?"""
    front = {a}
    seen = set()
    while front:
        nxt = set()
        for u in front:
            for v in succ.get(u, ()):
                if v == b:
                    return True
                if v not in seen and frame[v] < fb:
                    seen.add(v); nxt.add(v)
        front = nxt
    return False


def _rate(num, den):
    return float(num) / float(den) if den else float("nan")


# ------------------------------------------------------------------ main
def score(gt: pd.DataFrame, spots: pd.DataFrame, edges: pd.DataFrame, p: GTParams = GTParams(),
          frames: tuple[int, int] | None = None, return_details: bool = False):
    """Score a tracking (forward time) against cell ground truth. `frames=(lo, hi)` restricts the
    evaluation to lo <= FRAME < hi (edges must have both ends inside)."""
    gt = gt.reset_index(drop=True)
    if frames is not None:
        lo, hi = frames
        gt = gt[(gt.FRAME >= lo) & (gt.FRAME < hi)].reset_index(drop=True)
        spots = spots[(spots.FRAME >= lo) & (spots.FRAME < hi)]
        edges = edges[edges.SPOT_SOURCE_ID.isin(spots.ID) & edges.SPOT_TARGET_ID.isin(spots.ID)]
    spots = spots.reset_index(drop=True)
    edges = edges.reset_index(drop=True)
    res: dict = {"frames": frames, "n_gt": len(gt), "n_cells": int(gt.CELL_ID.nunique()), "n_spots": len(spots),
                 "n_edges": len(edges)}
    a_of, tp = assign_cells(gt, spots, p)
    gt = gt.assign(SPOT=a_of)
    det = a_of >= 0
    clustered = (gt[p.crowd_col].to_numpy() >= p.crowd_min) if p.crowd_col in gt else np.zeros(len(gt), bool)
    dim = (gt[p.dim_col].to_numpy() < p.dim_thr) if p.dim_col in gt else np.zeros(len(gt), bool)

    # ---- DET
    res["DET_recall"] = _rate(det.sum(), len(gt))
    splits = [("isolated", ~clustered), ("clustered", clustered), ("bright", ~dim), ("dim", dim)]
    if p.dim_col2 in gt:                                   # intrinsic brightness (no motion smear)
        dim2 = gt[p.dim_col2].to_numpy() < p.dim_thr
        splits += [("brightI", ~dim2), ("dimI", dim2)]
    for name, m in splits:
        res[f"DET_recall_{name}"] = _rate(det[m].sum(), m.sum())
        res[f"frac_{name}"] = _rate(m.sum(), len(gt))
    res["DET_precision"] = _rate(tp.sum(), len(spots))
    used = pd.Series(a_of[det]).value_counts()
    res["cells_per_spot"] = float(used.mean()) if len(used) else float("nan")

    # ---- LNK
    sid = spots.ID.to_numpy()
    sframe = dict(zip(sid, spots.FRAME.to_numpy()))
    ekey = set(zip(edges.SPOT_SOURCE_ID.to_numpy().tolist(), edges.SPOT_TARGET_ID.to_numpy().tolist()))
    g = gt.sort_values(["CELL_ID", "FRAME"]).reset_index()             # 'index' = original gt row
    same = (g.CELL_ID.to_numpy()[1:] == g.CELL_ID.to_numpy()[:-1])
    dt = g.FRAME.to_numpy()[1:] - g.FRAME.to_numpy()[:-1]
    cons = same & (dt == 1)
    sa, sb = g.SPOT.to_numpy()[:-1], g.SPOT.to_numpy()[1:]
    both = cons & (sa >= 0) & (sb >= 0)
    ok = np.array([(int(x), int(y)) in ekey for x, y in zip(sa[both], sb[both])], bool)
    corr = np.zeros(len(sa), bool); corr[np.nonzero(both)[0][ok]] = True
    cl_t = clustered[g["index"].to_numpy()[:-1]]; dim_t = dim[g["index"].to_numpy()[:-1]]
    res["LNK_n_pairs"] = int(both.sum())
    res["LNK_acc"] = _rate(corr[both].sum(), both.sum())
    for name, m in [("isolated", ~cl_t), ("clustered", cl_t), ("bright", ~dim_t), ("dim", dim_t)]:
        res[f"LNK_acc_{name}"] = _rate(corr[both & m].sum(), (both & m).sum())
    res["LNK_follow_all"] = _rate(corr[cons].sum(), cons.sum())
    # gap-bridged: consecutive ASSIGNED frames of a cell with 2 <= gap <= max_gap
    ga = g[g.SPOT >= 0]
    s2 = ga.CELL_ID.to_numpy()[1:] == ga.CELL_ID.to_numpy()[:-1]
    d2 = ga.FRAME.to_numpy()[1:] - ga.FRAME.to_numpy()[:-1]
    gp = s2 & (d2 >= 2) & (d2 <= p.max_gap)
    if gp.any():
        succ: dict = {}
        for u, v in zip(edges.SPOT_SOURCE_ID.to_numpy(), edges.SPOT_TARGET_ID.to_numpy()):
            succ.setdefault(int(u), []).append(int(v))
        A = ga.SPOT.to_numpy()[:-1][gp]; B = ga.SPOT.to_numpy()[1:][gp]
        okg = [_reachable(int(x), int(y), sframe[int(y)], succ, sframe) for x, y in zip(A, B)]
        res["LNK_n_gap_pairs"] = int(gp.sum()); res["LNK_acc_gap"] = _rate(sum(okg), len(okg))
    else:
        res["LNK_n_gap_pairs"] = 0; res["LNK_acc_gap"] = float("nan")
    # edge precision: does the edge follow at least one cell?
    if len(edges):
        A_ = pd.DataFrame({"CELL_ID": gt.CELL_ID.to_numpy()[det], "SPOT": a_of[det]})
        e = edges[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]].reset_index().rename(columns={"index": "E"})
        m1 = e.merge(A_.rename(columns={"SPOT": "SPOT_SOURCE_ID"}), on="SPOT_SOURCE_ID")
        m2 = m1.merge(A_.rename(columns={"SPOT": "SPOT_TARGET_ID"}), on=["SPOT_TARGET_ID", "CELL_ID"])
        good = np.zeros(len(e), bool); good[m2.E.unique()] = True
        tps = set(sid[tp].tolist())
        both_tp = e.SPOT_SOURCE_ID.isin(tps).to_numpy() & e.SPOT_TARGET_ID.isin(tps).to_numpy()
        res["EDGE_P"] = _rate(good.sum(), len(e))
        res["EDGE_P_tp"] = _rate(good[both_tp].sum(), both_tp.sum())
    else:
        res["EDGE_P"] = res["EDGE_P_tp"] = float("nan")

    # ---- TRJ
    life = gt.groupby("CELL_ID").size()
    for lname, lin in [("tracklet", True), ("tree", False)]:
        lab = _labels(sid, edges, lin)
        L = np.full(len(gt), -1, np.int64)
        L[det] = lab.reindex(a_of[det]).to_numpy()
        df = pd.DataFrame({"CELL_ID": gt.CELL_ID.to_numpy()[det], "L": L[det]})
        ct = df.value_counts().rename("n").reset_index()
        maj = ct.groupby("CELL_ID").n.max()
        res[f"FOLLOW_{lname}"] = _rate(maj.sum(), life.sum())
        # switches between consecutive assigned frames
        Lg = L[g["index"].to_numpy()]
        sw_pairs = same & (Lg[:-1] >= 0) & (Lg[1:] >= 0)
        res[f"SWITCH_per100_{lname}"] = 100 * _rate((Lg[:-1] != Lg[1:])[sw_pairs].sum(), sw_pairs.sum())
        # strict one-to-one IDF1
        if len(ct):
            ua, ia = np.unique(ct.CELL_ID, return_inverse=True)
            ub, ib = np.unique(ct.L, return_inverse=True)
            if len(ua) * len(ub) <= 1.5e8:
                W = np.zeros((len(ua), len(ub)), np.float32); W[ia, ib] = ct.n.to_numpy()
                r, c = linear_sum_assignment(W, maximize=True); idtp = float(W[r, c].sum())
            else:
                idtp, ua_, ub_ = 0.0, set(), set()
                for x, y, n in ct.sort_values("n", ascending=False)[["CELL_ID", "L", "n"]].itertuples(index=False):
                    if x not in ua_ and y not in ub_:
                        ua_.add(x); ub_.add(y); idtp += n
        else:
            idtp = 0.0
        res[f"IDR_{lname}"] = _rate(idtp, len(gt)); res[f"IDP_{lname}"] = _rate(idtp, len(spots))
        res[f"IDF1_{lname}"] = _rate(2 * idtp, len(gt) + len(spots))
    # follow restricted to cells that are mostly isolated vs mostly clustered over their life
    lab = _labels(sid, edges, True)
    L = np.full(len(gt), -1, np.int64); L[det] = lab.reindex(a_of[det]).to_numpy()
    cl_frac = pd.Series(clustered.astype(float)).groupby(gt.CELL_ID.to_numpy()).mean()
    df = pd.DataFrame({"CELL_ID": gt.CELL_ID.to_numpy()[det], "L": L[det]})
    maj = df.value_counts().rename("n").reset_index().groupby("CELL_ID").n.max().reindex(life.index).fillna(0)
    for name, m in [("isolated_cells", cl_frac < 0.5), ("clustered_cells", cl_frac >= 0.5)]:
        m = m.reindex(life.index).fillna(False).to_numpy()
        res[f"FOLLOW_tracklet_{name}"] = _rate(maj[m].sum(), life[m].sum())

    # ---- VEL
    if len(edges):
        S = spots.set_index("ID")
        e = edges[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]].copy()
        fs_ = S.FRAME.reindex(e.SPOT_SOURCE_ID).to_numpy(); ft_ = S.FRAME.reindex(e.SPOT_TARGET_ID).to_numpy()
        e = e[(ft_ - fs_) == 1]
        dx = S.POSITION_X.reindex(e.SPOT_TARGET_ID).to_numpy() - S.POSITION_X.reindex(e.SPOT_SOURCE_ID).to_numpy()
        dy = S.POSITION_Y.reindex(e.SPOT_TARGET_ID).to_numpy() - S.POSITION_Y.reindex(e.SPOT_SOURCE_ID).to_numpy()
        e = e.assign(d=np.hypot(dx, dy)).sort_values("d").drop_duplicates("SPOT_SOURCE_ID")
        idx = pd.Index(sid)
        nxt = np.full(len(sid), -1, np.int64)
        nxt[idx.get_indexer(e.SPOT_SOURCE_ID)] = idx.get_indexer(e.SPOT_TARGET_ID)
    else:
        nxt = np.full(len(sid), -1, np.int64); idx = pd.Index(sid)
    px = spots.POSITION_X.to_numpy(float); py = spots.POSITION_Y.to_numpy(float)
    key = pd.Series(np.arange(len(gt)), index=pd.MultiIndex.from_arrays([gt.CELL_ID.to_numpy(), gt.FRAME.to_numpy()]))
    for k in p.vel_lags:
        rows = np.nonzero(det)[0]
        cur = idx.get_indexer(a_of[rows])
        for _ in range(k):
            cur = np.where(cur >= 0, nxt[np.maximum(cur, 0)], -1)
        later = key.reindex(pd.MultiIndex.from_arrays([gt.CELL_ID.to_numpy()[rows], gt.FRAME.to_numpy()[rows] + k])).to_numpy()
        ok = (cur >= 0) & ~np.isnan(later)
        res[f"VEL{k}_cov"] = _rate(ok.sum(), len(gt))
        if not ok.any():
            continue
        r0, r1 = rows[ok], later[ok].astype(np.int64)
        s0 = idx.get_indexer(a_of[r0]); s1 = cur[ok]
        vt = np.c_[px[s1] - px[s0], py[s1] - py[s0]] / k
        vg = np.c_[gt[p.x_col].to_numpy()[r1] - gt[p.x_col].to_numpy()[r0], gt[p.y_col].to_numpy()[r1] - gt[p.y_col].to_numpy()[r0]] / k
        err = np.hypot(*(vt - vg).T)
        st, sg = np.hypot(*vt.T), np.hypot(*vg.T)
        res[f"VEL{k}_err_med"] = float(np.median(err))
        res[f"VEL{k}_err_p90"] = float(np.quantile(err, 0.9))
        res[f"VEL{k}_speed_true"] = float(sg.mean()); res[f"VEL{k}_speed_trk"] = float(st.mean())
        mv = sg > 0.05
        res[f"VEL{k}_speed_ratio_med"] = float(np.median(st[mv] / sg[mv])) if mv.any() else float("nan")
        if "X" in gt and "Y" in gt:
            vr = np.c_[gt.X.to_numpy()[r1] - gt.X.to_numpy()[r0], gt.Y.to_numpy()[r1] - gt.Y.to_numpy()[r0]] / k
            res[f"VEL{k}_err_med_raw"] = float(np.median(np.hypot(*(vt - vr).T)))
            res[f"VEL{k}_speed_raw"] = float(np.hypot(*vr.T).mean())
    if return_details:
        return res, gt
    return res


# ------------------------------------------------------------------ convenience
HEADLINE = ["DET_recall", "DET_recall_dim", "DET_recall_bright", "DET_recall_isolated", "DET_recall_clustered",
            "DET_precision", "cells_per_spot", "LNK_acc", "LNK_acc_isolated", "LNK_acc_clustered", "LNK_acc_gap",
            "LNK_follow_all", "EDGE_P", "FOLLOW_tracklet", "SWITCH_per100_tracklet", "IDF1_tracklet", "FOLLOW_tree",
            "VEL1_cov", "VEL1_err_med", "VEL5_cov", "VEL5_err_med", "VEL5_speed_ratio_med"]


def score_dir(gt: pd.DataFrame, out_dir, p: GTParams = GTParams(), frames=None) -> dict:
    """Score a tracker output directory containing spots.parquet + edges.parquet (forward time)."""
    from pathlib import Path
    d = Path(out_dir)
    return score(gt, pd.read_parquet(d / "spots.parquet"), pd.read_parquet(d / "edges.parquet"), p, frames)
