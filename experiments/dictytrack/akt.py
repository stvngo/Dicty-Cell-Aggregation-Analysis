"""Port of TrackMate's Advanced Kalman Tracker (AdvancedKalmanTracker = KalmanTracker +
SegmentTracker), read from trackmate-sc/TrackMate @ bce6e7c on 2026-12-05.

KalmanTracker (per frame, frames in order):
  1. every active constant-velocity Kalman filter predicts a position;
  2. predictions <-> this frame's spots: Jaqaman LAP on squared distance, candidates with
     cost < kalman_radius^2, alternative cost = 1.05 * max(candidate costs); a match adds
     an edge (filter's last spot -> spot), updates the filter;
  3. previous frame's orphan spots <-> this frame's still-unlinked spots: same LAP with
     cost < initial_radius^2; each match adds an edge and starts a new filter whose
     velocity is the displacement of that first link;
  4. unmatched filters coast (X = prediction); a filter is dropped once its CUMULATIVE
     number of missed frames exceeds max_frame_gap (nOcclusion is never reset).
  Filter: process std (position & velocity) = kalman_radius/3, measurement std =
  mean RADIUS of the second non-empty frame / 10, P0 = Double.MIN_NORMAL * I.
SegmentTracker (one global LAP over the whole movie):
  segments = connected components with >= 2 spots; candidates
  gap closing  end -> start,   1 <= dt <= max_frame_gap, d^2 <= gap_max_distance^2
  merging      end -> middle,  dt == 1,                  d^2 <= merge_max_distance^2
  splitting    middle -> start, dt == 1,                 d^2 <= split_max_distance^2
  alternative cost = alt_factor * percentile(all candidate costs, cutoff_percentile).
The LAP is solved exactly (scipy sparse min-weight perfect matching on the Jaqaman
augmented matrix). Ties may be broken differently from TrackMate's LAPJV.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

MIN_NORMAL = 2.2250738585072014e-308


@dataclass
class AKTParams:
    kalman_radius: float = 5.0          # KEY_KALMAN_SEARCH_RADIUS
    initial_radius: float = 5.0         # KEY_LINKING_MAX_DISTANCE
    max_frame_gap: int = 30             # KEY_GAP_CLOSING_MAX_FRAME_GAP
    allow_gap_closing: bool = True
    gap_max_distance: float = 15.0
    allow_merging: bool = True
    merge_max_distance: float = 15.0
    allow_splitting: bool = True
    split_max_distance: float = 15.0
    alt_factor: float = 1.05            # KEY_ALTERNATIVE_LINKING_COST_FACTOR
    cutoff_percentile: float = 0.9      # KEY_CUTOFF_PERCENTILE
    percentile_method: str = "higher"
    kalman_occlusion_cumulative: bool = True   # TrackMate behaviour; False = reset on detection
    # --- optional extensions (exp 17, 2026-12-08); the defaults (None) reproduce TrackMate exactly -------------
    kalman_max_coast: int | None = None   # drop a filter after this many CONSECUTIVE frames without a detection
                                          # (TrackMate keeps coasting along the predicted velocity up to max_frame_gap)
    max_link_disp: float | None = None    # Kalman-stage link allowed only if |new detection - last detection| <=
    max_link_disp_per_frame: float = 1.0  #   max_link_disp + max_link_disp_per_frame * (frames since last detection - 1)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- LAP
def jaqaman_lap(rows: np.ndarray, cols: np.ndarray, costs: np.ndarray, alt: float):
    """Solve the Jaqaman augmented LAP. rows/cols are integer labels (any values).
    Returns list of (row_label, col_label, cost) for linked pairs."""
    if len(costs) == 0:
        return []
    ur, ri = np.unique(rows, return_inverse=True)
    uc, ci = np.unique(cols, return_inverse=True)
    R, C = len(ur), len(uc)
    # Costs are divided by alt (TrackMate costs can be as small as Double.MIN_NORMAL, which
    # would vanish next to any offset), then shifted by +1 so that every entry is stored
    # explicitly. Both transformations leave the optimal perfect matching unchanged
    # (every perfect matching uses exactly R + C entries).
    scale = alt if alt > 0 else 1.0
    r_idx = np.concatenate([ri, np.arange(R), R + np.arange(C), R + ci])
    c_idx = np.concatenate([ci, C + np.arange(R), np.arange(C), C + ri])
    vals = np.concatenate([costs / scale, np.full(R, alt / scale), np.full(C, alt / scale),
                           np.full(len(costs), alt / scale)]) + 1.0
    M = csr_matrix((vals, (r_idx, c_idx)), shape=(R + C, C + R))
    rr, cc = min_weight_full_bipartite_matching(M)
    match = np.empty(R + C, dtype=np.int64); match[rr] = cc
    out = []
    lut = {(a, b): k for k, (a, b) in enumerate(zip(ri.tolist(), ci.tolist()))}
    for r in range(R):
        c = int(match[r])
        if c < C:
            out.append((ur[r], uc[c], costs[lut[(r, c)]]))
    return out


def _alt_cost(costs: np.ndarray, factor: float, percentile: float, method: str = "higher") -> float:
    if percentile == 1:
        return factor * float(np.max(costs))
    return factor * float(np.percentile(costs, 100 * percentile, method=method))


# ---------------------------------------------------------------- Kalman stage
class _KF:
    """Batched CVM Kalman filters (2D positions; z is identically 0 so it is dropped:
    the x/y blocks of TrackMate's 6x6 system are independent of z)."""

    def __init__(self, q_std: float, r_std: float):
        self.A = np.eye(4); self.A[0, 2] = self.A[1, 3] = 1
        self.Q = np.diag([q_std ** 2, q_std ** 2, q_std ** 2, q_std ** 2])
        self.R = np.eye(2) * r_std ** 2
        self.H = np.zeros((2, 4)); self.H[0, 0] = self.H[1, 1] = 1


def kalman_stage(spots: pd.DataFrame, p: AKTParams, log=print):
    """spots: ID, FRAME, POSITION_X, POSITION_Y, RADIUS. Returns edges DataFrame."""
    frames = {f: g for f, g in spots.sort_values("ID").groupby("FRAME")}
    keys = sorted(frames)
    pos = spots.set_index("ID")[["POSITION_X", "POSITION_Y"]]
    edges_s, edges_t, edges_c, edges_k = [], [], [], []
    if len(keys) < 2:
        return pd.DataFrame(columns=["SPOT_SOURCE_ID", "SPOT_TARGET_ID", "LINK_COST"])
    first, second = keys[0], keys[1]
    r_std = frames[second].RADIUS.mean() / 10.0
    kf = _KF(p.kalman_radius / 3.0, r_std)
    # filter state arrays
    X = np.zeros((0, 4)); P = np.zeros((0, 4, 4)); last = np.zeros(0, np.int64); nocc = np.zeros(0, np.int64)
    miss = np.zeros(0, np.int64); lastxy = np.zeros((0, 2)); lastf = np.zeros(0, np.int64)   # for the exp 17 options
    prev_orphans = frames[first][["ID", "POSITION_X", "POSITION_Y"]].to_numpy()
    maxc, maxc0 = p.kalman_radius ** 2, p.initial_radius ** 2
    t0 = time.time()
    for f in range(second, keys[-1] + 1):
        g = frames.get(f)
        meas = g[["ID", "POSITION_X", "POSITION_Y"]].to_numpy() if g is not None else np.zeros((0, 3))
        n = len(X)
        # 1. predict
        Xp = X @ kf.A.T
        Pp = kf.A @ P @ kf.A.T + kf.Q if n else P
        childless = np.ones(n, bool)
        orphan = np.ones(len(meas), bool)
        # 2. link predictions to measurements
        if n and len(meas):
            tr = cKDTree(meas[:, 1:3])
            pairs = tr.query_ball_point(Xp[:, :2], r=p.kalman_radius)
            ri = np.repeat(np.arange(n), [len(q) for q in pairs])
            if len(ri):
                ci = np.concatenate([np.asarray(q, int) for q in pairs])
                d2 = ((Xp[ri, :2] - meas[ci, 1:3]) ** 2).sum(1)
                d2[d2 == 0] = MIN_NORMAL  # SquareDistCostFunction
                ok = d2 < maxc
                if p.max_link_disp is not None:
                    disp = np.hypot(*(meas[ci, 1:3] - lastxy[ri]).T)
                    ok &= disp <= p.max_link_disp + p.max_link_disp_per_frame * (f - lastf[ri] - 1)
                ri, ci, d2 = ri[ok], ci[ok], d2[ok]
            if len(ri):
                alt = _alt_cost(d2, p.alt_factor, 1.0)
                for r, c, cost in jaqaman_lap(ri, ci, d2, alt):
                    edges_s.append(last[r]); edges_t.append(int(meas[c, 0])); edges_c.append(cost)
                    edges_k.append("kalman")
                    # update
                    S = kf.H @ Pp[r] @ kf.H.T + kf.R
                    K = Pp[r] @ kf.H.T @ np.linalg.inv(S)
                    z = meas[c, 1:3]
                    X[r] = Xp[r] + K @ (z - kf.H @ Xp[r])
                    P[r] = (np.eye(4) - K @ kf.H) @ Pp[r]
                    last[r] = int(meas[c, 0])
                    lastxy[r] = z; lastf[r] = f; miss[r] = 0
                    orphan[c] = False
                    childless[r] = False
                    if not p.kalman_occlusion_cumulative:
                        nocc[r] = 0
        # 3. nucleate new filters from previous orphans -> current orphans
        newX, newlast, newxy = [], [], []
        cur = meas[orphan]
        if len(prev_orphans) and len(cur):
            tr = cKDTree(cur[:, 1:3])
            pairs = tr.query_ball_point(prev_orphans[:, 1:3], r=p.initial_radius)
            ri = np.repeat(np.arange(len(prev_orphans)), [len(q) for q in pairs])
            if len(ri):
                ci = np.concatenate([np.asarray(q, int) for q in pairs])
                d2 = ((prev_orphans[ri, 1:3] - cur[ci, 1:3]) ** 2).sum(1)
                d2[d2 == 0] = MIN_NORMAL
                ok = d2 < maxc0
                ri, ci, d2 = ri[ok], ci[ok], d2[ok]
            if len(ri):
                alt = _alt_cost(d2, p.alt_factor, 1.0)
                taken = np.zeros(len(cur), bool)
                for r, c, cost in jaqaman_lap(ri, ci, d2, alt):
                    s, t = prev_orphans[r], cur[c]
                    edges_s.append(int(s[0])); edges_t.append(int(t[0])); edges_c.append(cost)
                    edges_k.append("nucleate")
                    newX.append([t[1], t[2], t[1] - s[1], t[2] - s[2]]); newlast.append(int(t[0])); newxy.append([t[1], t[2]])
                    taken[c] = True
                cur = cur[~taken]
        prev_orphans = cur
        # 4. coast childless filters, drop the ones occluded too long
        if n:
            X[childless] = Xp[childless]
            P[childless] = Pp[childless]
            nocc[childless] += 1
            miss[childless] += 1
            keep = nocc <= p.max_frame_gap
            if p.kalman_max_coast is not None:
                keep &= miss <= p.kalman_max_coast
            X, P, last, nocc = X[keep], P[keep], last[keep], nocc[keep]
            miss, lastxy, lastf = miss[keep], lastxy[keep], lastf[keep]
        if newX:
            k = len(newX)
            X = np.vstack([X, np.array(newX)])
            P = np.concatenate([P, np.repeat(np.eye(4)[None] * MIN_NORMAL, k, 0)])
            last = np.concatenate([last, newlast]); nocc = np.concatenate([nocc, np.zeros(k, np.int64)])
            miss = np.concatenate([miss, np.zeros(k, np.int64)]); lastxy = np.vstack([lastxy, np.array(newxy)]); lastf = np.concatenate([lastf, np.full(k, f)])
        if f % 500 == 0:
            log(f"  kalman frame {f}: active filters {len(X)}, edges {len(edges_s)}, {time.time() - t0:.0f}s")
    return pd.DataFrame({"SPOT_SOURCE_ID": np.array(edges_s, np.int64), "SPOT_TARGET_ID": np.array(edges_t, np.int64),
                         "LINK_COST": np.array(edges_c, float), "STAGE": edges_k})


# ---------------------------------------------------------------- segment stage
def segment_stage(spots: pd.DataFrame, edges: pd.DataFrame, p: AKTParams, log=print):
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix
    if not (p.allow_gap_closing or p.allow_merging or p.allow_splitting):
        return edges.iloc[:0]
    ids = pd.Index(spots.ID.to_numpy())
    s = ids.get_indexer(edges.SPOT_SOURCE_ID); t = ids.get_indexer(edges.SPOT_TARGET_ID)
    n = len(ids)
    _, lab = connected_components(coo_matrix((np.ones(len(s)), (s, t)), shape=(n, n)), directed=False)
    sp = spots.assign(SEG=lab)
    size = sp.SEG.map(sp.SEG.value_counts())
    sp = sp[size >= 2].sort_values(["SEG", "FRAME"])
    g = sp.groupby("SEG")
    starts = g.head(1); ends = g.tail(1)
    middles = sp[~sp.ID.isin(starts.ID) & ~sp.ID.isin(ends.ID)]
    src, tgt, cost = [], [], []

    def cand(A, B, dt_min, dt_max, dmax):
        if len(A) == 0 or len(B) == 0:
            return
        tb = cKDTree(np.c_[B.POSITION_X, B.POSITION_Y])
        pa = np.c_[A.POSITION_X, A.POSITION_Y]
        lists = tb.query_ball_point(pa, r=dmax + 1e-9)
        ai = np.repeat(np.arange(len(A)), [len(q) for q in lists])
        if len(ai) == 0:
            return
        bi = np.concatenate([np.asarray(q, int) for q in lists])
        dt = B.FRAME.to_numpy()[bi] - A.FRAME.to_numpy()[ai]
        d2 = ((pa[ai] - np.c_[B.POSITION_X, B.POSITION_Y][bi]) ** 2).sum(1)
        d2[d2 == 0] = MIN_NORMAL
        ok = (dt >= dt_min) & (dt <= dt_max) & (d2 <= dmax ** 2)
        src.append(A.ID.to_numpy()[ai[ok]]); tgt.append(B.ID.to_numpy()[bi[ok]]); cost.append(d2[ok])

    if p.allow_gap_closing:
        cand(ends, starts, 1, p.max_frame_gap, p.gap_max_distance)
    if p.allow_merging:
        cand(ends, middles, 1, 1, p.merge_max_distance)
    if p.allow_splitting:
        cand(middles, starts, 1, 1, p.split_max_distance)
    if not src:
        return edges.iloc[:0]
    src, tgt, cost = np.concatenate(src), np.concatenate(tgt), np.concatenate(cost)
    log(f"  segment stage: {len(starts)} segments, {len(cost)} candidates")
    if len(cost) == 0:
        return edges.iloc[:0]
    alt = _alt_cost(cost, p.alt_factor, p.cutoff_percentile, p.percentile_method)
    links = jaqaman_lap(src, tgt, cost, alt)
    return pd.DataFrame(links, columns=["SPOT_SOURCE_ID", "SPOT_TARGET_ID", "LINK_COST"]).astype(
        {"SPOT_SOURCE_ID": np.int64, "SPOT_TARGET_ID": np.int64})


def track(spots: pd.DataFrame, p: AKTParams, log=print) -> pd.DataFrame:
    t0 = time.time()
    e1 = kalman_stage(spots, p, log)
    log(f"  kalman stage: {len(e1)} edges in {time.time() - t0:.0f}s")
    e2 = segment_stage(spots, e1, p, log)
    e2 = e2.assign(STAGE="segment")
    log(f"  segment stage: {len(e2)} edges, total {time.time() - t0:.0f}s")
    return pd.concat([e1, e2], ignore_index=True)
