"""Reference-free descriptors of a tracking (spots + edges)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def describe(spots: pd.DataFrame, edges: pd.DataFrame) -> dict:
    s = spots.set_index("ID")
    e = edges[edges.SPOT_SOURCE_ID.isin(s.index) & edges.SPOT_TARGET_ID.isin(s.index)]
    a, b = s.loc[e.SPOT_SOURCE_ID], s.loc[e.SPOT_TARGET_ID]
    dt = b.FRAME.to_numpy() - a.FRAME.to_numpy()
    d = np.hypot(b.POSITION_X.to_numpy() - a.POSITION_X.to_numpy(), b.POSITION_Y.to_numpy() - a.POSITION_Y.to_numpy())
    indeg = e.SPOT_TARGET_ID.value_counts(); outdeg = e.SPOT_SOURCE_ID.value_counts()
    # tracklets = maximal chains with in=out=1 interior
    keep = (outdeg.reindex(e.SPOT_SOURCE_ID).to_numpy() == 1) & (indeg.reindex(e.SPOT_TARGET_ID).to_numpy() == 1)
    idx = pd.Index(s.index)
    si, ti = idx.get_indexer(e.SPOT_SOURCE_ID[keep]), idx.get_indexer(e.SPOT_TARGET_ID[keep])
    n = len(idx)
    _, lab = connected_components(coo_matrix((np.ones(len(si)), (si, ti)), shape=(n, n)), directed=False)
    span = pd.DataFrame({"lab": lab, "f": s.FRAME.to_numpy()}).groupby("lab").f.agg(["min", "max", "size"])
    length = (span["max"] - span["min"] + 1)
    per_det = length.reindex(lab).to_numpy()  # tracklet duration seen from each detection
    linked = idx.isin(pd.Index(e.SPOT_SOURCE_ID).union(pd.Index(e.SPOT_TARGET_ID)))
    return {
        "n_spots": int(len(s)), "n_edges": int(len(e)), "frac_spots_linked": float(linked.mean()),
        "n_tracklets(>=2)": int((span["size"] >= 2).sum()),
        "tracklet_len_mean(frames, per detection)": float(per_det.mean()),
        "tracklet_len_median(frames, per detection)": float(np.median(per_det)),
        "n_merges": int((indeg >= 2).sum()), "n_splits": int((outdeg >= 2).sum()),
        "edges_gap>1": int((dt > 1).sum()), "link_len_p50": float(np.median(d)) if len(d) else np.nan,
        "link_len_p99": float(np.percentile(d, 99)) if len(d) else np.nan, "link_len_max": float(d.max()) if len(d) else np.nan,
        "frac_zero_length_links": float(np.mean(d == 0)) if len(d) else np.nan,
    }
