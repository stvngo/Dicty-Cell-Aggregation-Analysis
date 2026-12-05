"""Compare a predicted tracking against the TrackMate reference.

The reference is NOT ground truth. It is the TrackMate/AKT output we try to reproduce.
"Agreement" metrics below are therefore reproduction scores.

Metrics
-------
DET   per-frame one-to-one matching of spot centroids (Hungarian, distance <= max_dist px).
      precision / recall / F1, plus |area| agreement of matched pairs.
LNK   an edge (u->v) of one graph is recovered if both endpoints are matched and the
      other graph has the edge (m(u)->m(v)). Edges that skip frames (gap closing) count too.
EVT   merge (in-degree >= 2) and split (out-degree >= 2) nodes: P/R/F1 of matched nodes.
IDF1  identity F1 (Ristani et al. 2016) over (a) connected components ("trees", what
      TrackMate calls a track) and (b) tracklets = maximal linear chains between
      merge/split events. (b) is the more meaningful one for merging clusters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .io import Tracking


def match_detections(ref: pd.DataFrame, pred: pd.DataFrame, max_dist: float = 2.0) -> pd.DataFrame:
    """One-to-one per-frame matching. Returns columns ref_id, pred_id, dist, FRAME."""
    out = []
    pg = {f: g for f, g in pred.groupby("FRAME")}
    for f, gr in ref.groupby("FRAME"):
        gp = pg.get(f)
        if gp is None or len(gp) == 0:
            continue
        a = gr[["POSITION_X", "POSITION_Y"]].to_numpy()
        b = gp[["POSITION_X", "POSITION_Y"]].to_numpy()
        tb = cKDTree(b)
        pairs = cKDTree(a).query_ball_tree(tb, r=max_dist)
        rows = np.repeat(np.arange(len(a)), [len(p) for p in pairs])
        if len(rows) == 0:
            continue
        cols = np.concatenate([np.asarray(p, dtype=int) for p in pairs])
        # solve only on the connected sub-blocks: dense on unique rows/cols is fine here
        ur, ri = np.unique(rows, return_inverse=True)
        uc, ci = np.unique(cols, return_inverse=True)
        d = np.linalg.norm(a[rows] - b[cols], axis=1)
        C = np.full((len(ur), len(uc)), 1e6)
        C[ri, ci] = d
        r, c = linear_sum_assignment(C)
        ok = C[r, c] <= max_dist
        out.append(pd.DataFrame({
            "ref_id": gr.ID.to_numpy()[ur[r[ok]]],
            "pred_id": gp.ID.to_numpy()[uc[c[ok]]],
            "dist": C[r, c][ok],
            "FRAME": f,
        }))
    if not out:
        return pd.DataFrame(columns=["ref_id", "pred_id", "dist", "FRAME"])
    return pd.concat(out, ignore_index=True)


def _prf(tp_p, n_p, tp_r, n_r):
    p = tp_p / n_p if n_p else np.nan
    r = tp_r / n_r if n_r else np.nan
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def _components(spot_ids: np.ndarray, edges: pd.DataFrame, linear_only: bool) -> pd.Series:
    idx = pd.Index(spot_ids)
    e = edges
    if linear_only:
        outdeg = e.SPOT_SOURCE_ID.value_counts()
        indeg = e.SPOT_TARGET_ID.value_counts()
        keep = (outdeg.reindex(e.SPOT_SOURCE_ID).to_numpy() == 1) & (indeg.reindex(e.SPOT_TARGET_ID).to_numpy() == 1)
        e = e[keep]
    s = idx.get_indexer(e.SPOT_SOURCE_ID)
    t = idx.get_indexer(e.SPOT_TARGET_ID)
    ok = (s >= 0) & (t >= 0)
    n = len(idx)
    g = coo_matrix((np.ones(ok.sum()), (s[ok], t[ok])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return pd.Series(lab, index=idx)


def _idf1(m: pd.DataFrame, ref_lab: pd.Series, pred_lab: pd.Series) -> dict:
    a = ref_lab.reindex(m.ref_id).to_numpy()
    b = pred_lab.reindex(m.pred_id).to_numpy()
    ct = pd.DataFrame({"a": a, "b": b}).value_counts().reset_index(name="n")
    ua, ia = np.unique(ct.a, return_inverse=True)
    ub, ib = np.unique(ct.b, return_inverse=True)
    if len(ua) * len(ub) <= 1.5e8:
        W = np.zeros((len(ua), len(ub)), dtype=np.float32)
        W[ia, ib] = ct.n.to_numpy()
        r, c = linear_sum_assignment(W, maximize=True)
        idtp = float(W[r, c].sum())
    else:  # greedy fallback for huge problems
        ct = ct.sort_values("n", ascending=False)
        used_a, used_b, idtp = set(), set(), 0.0
        for x, y, n in ct[["a", "b", "n"]].itertuples(index=False):
            if x not in used_a and y not in used_b:
                used_a.add(x); used_b.add(y); idtp += n
    n_ref, n_pred = len(ref_lab), len(pred_lab)
    return {"IDTP": idtp, "IDP": idtp / n_pred, "IDR": idtp / n_ref, "IDF1": 2 * idtp / (n_ref + n_pred)}


def compare(ref: Tracking, pred: Tracking, max_dist: float = 2.0, frames: tuple[int, int] | None = None) -> dict:
    """Full comparison. `frames=(lo, hi)` restricts to lo <= FRAME < hi (both graphs)."""
    rs, ps, re_, pe = ref.spots, pred.spots, ref.edges, pred.edges
    if frames is not None:
        lo, hi = frames
        rs = rs[(rs.FRAME >= lo) & (rs.FRAME < hi)]
        ps = ps[(ps.FRAME >= lo) & (ps.FRAME < hi)]
        re_ = re_[re_.SPOT_SOURCE_ID.isin(rs.ID) & re_.SPOT_TARGET_ID.isin(rs.ID)]
        pe = pe[pe.SPOT_SOURCE_ID.isin(ps.ID) & pe.SPOT_TARGET_ID.isin(ps.ID)]
    m = match_detections(rs, ps, max_dist)
    r2p = pd.Series(m.pred_id.to_numpy(), index=m.ref_id.to_numpy())
    p2r = pd.Series(m.ref_id.to_numpy(), index=m.pred_id.to_numpy())
    res: dict = {"max_dist": max_dist, "frames": frames}

    # DET
    p, r, f = _prf(len(m), len(ps), len(m), len(rs))
    res.update(DET_P=p, DET_R=r, DET_F1=f, n_ref_spots=len(rs), n_pred_spots=len(ps), n_matched=len(m),
               match_dist_mean=float(m.dist.mean()) if len(m) else np.nan)
    if "AREA" in rs and "AREA" in ps and len(m):
        ar = rs.set_index("ID").AREA.reindex(m.ref_id).to_numpy()
        ap = ps.set_index("ID").AREA.reindex(m.pred_id).to_numpy()
        res["area_exact_frac"] = float(np.mean(np.isclose(ar, ap)))
        res["area_rel_err_median"] = float(np.median(np.abs(ap - ar) / np.maximum(ar, 1)))

    # LNK
    pset = set(zip(pe.SPOT_SOURCE_ID.to_numpy(), pe.SPOT_TARGET_ID.to_numpy()))
    rset = set(zip(re_.SPOT_SOURCE_ID.to_numpy(), re_.SPOT_TARGET_ID.to_numpy()))
    ms, mt = r2p.reindex(re_.SPOT_SOURCE_ID).to_numpy(), r2p.reindex(re_.SPOT_TARGET_ID).to_numpy()
    tp_r = sum(1 for a, b in zip(ms, mt) if a == a and b == b and (int(a), int(b)) in pset)
    qs, qt = p2r.reindex(pe.SPOT_SOURCE_ID).to_numpy(), p2r.reindex(pe.SPOT_TARGET_ID).to_numpy()
    tp_p = sum(1 for a, b in zip(qs, qt) if a == a and b == b and (int(a), int(b)) in rset)
    p, r, f = _prf(tp_p, len(pe), tp_r, len(re_))
    res.update(LNK_P=p, LNK_R=r, LNK_F1=f, n_ref_edges=len(re_), n_pred_edges=len(pe))

    # EVT
    for name, col in [("MERGE", "SPOT_TARGET_ID"), ("SPLIT", "SPOT_SOURCE_ID")]:
        rn = re_[col].value_counts(); rn = set(rn[rn >= 2].index)
        pn = pe[col].value_counts(); pn = set(pn[pn >= 2].index)
        tp_r = sum(1 for u in rn if u in r2p.index and r2p[u] in pn)
        tp_p = sum(1 for u in pn if u in p2r.index and p2r[u] in rn)
        p, r, f = _prf(tp_p, len(pn), tp_r, len(rn))
        res.update({f"{name}_P": p, f"{name}_R": r, f"{name}_F1": f, f"n_ref_{name.lower()}": len(rn),
                    f"n_pred_{name.lower()}": len(pn)})

    # IDF1
    for name, lin in [("tree", False), ("tracklet", True)]:
        rl = _components(rs.ID.to_numpy(), re_, lin)
        pl = _components(ps.ID.to_numpy(), pe, lin)
        d = _idf1(m, rl, pl) if len(m) else {"IDF1": np.nan}
        res.update({f"{k}_{name}": v for k, v in d.items()})
    return res


def per_frame_det(ref: Tracking, pred: Tracking, max_dist: float = 2.0) -> pd.DataFrame:
    m = match_detections(ref.spots, pred.spots, max_dist)
    nr = ref.spots.groupby("FRAME").size().rename("n_ref")
    npred = pred.spots.groupby("FRAME").size().rename("n_pred")
    nm = m.groupby("FRAME").size().rename("n_match")
    df = pd.concat([nr, npred, nm], axis=1).fillna(0)
    df["P"] = df.n_match / df.n_pred.replace(0, np.nan)
    df["R"] = df.n_match / df.n_ref.replace(0, np.nan)
    df["F1"] = 2 * df.n_match / (df.n_ref + df.n_pred).replace(0, np.nan)
    return df
