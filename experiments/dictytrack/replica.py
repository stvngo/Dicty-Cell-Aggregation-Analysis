"""The exact TrackMate-replica detections of trial_5 (exp 01) with reference spot IDs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .io import REPO, load_reference

DETECTIONS = REPO / "experiments/01-trackmate-detector-replica-20261205-1515/runs/20261205-152739-detect_all/spots_all.parquet"
N_FRAMES = 4000


def replica_detections(path: Path = DETECTIONS, min_area: float = 19.0) -> pd.DataFrame:
    """AREA >= 19 detections in TrackMate (time-reversed) frame numbering. Spots identical to a
    reference spot carry its ID; the others get new IDs above the reference maximum."""
    ref = load_reference("trial_5").spots
    det = pd.read_parquet(path)
    det = det[det.AREA >= min_area - 1e-6].copy()
    det["RID"] = -1
    groups = det.groupby("FRAME").groups
    for f, rf in ref.groupby("FRAME"):
        g = det.loc[groups[f]]
        d, j = cKDTree(g[["POSITION_X", "POSITION_Y"]].to_numpy()).query(rf[["POSITION_X", "POSITION_Y"]].to_numpy())
        ok = d < 1e-6
        det.loc[g.index[j[ok]], "RID"] = rf.ID.to_numpy()[ok]
    extra = det.RID < 0
    det.loc[extra, "RID"] = ref.ID.max() + 1 + np.arange(extra.sum())
    det["ID"] = det.RID.astype(np.int64)
    return det.drop(columns="RID").reset_index(drop=True)


def to_forward(spots: pd.DataFrame) -> pd.DataFrame:
    """Tracking-time (reversed) frames -> real movie time."""
    s = spots.copy(); s["FRAME"] = N_FRAMES - 1 - s.FRAME
    return s


def edges_to_tracking_time(edges: pd.DataFrame) -> pd.DataFrame:
    """Edges built in forward time -> source/target swapped so source is earlier in tracking time."""
    return edges.rename(columns={"SPOT_SOURCE_ID": "SPOT_TARGET_ID", "SPOT_TARGET_ID": "SPOT_SOURCE_ID"})
