"""Tracker registry for the Capture 4 (highdensity_timeconvol) comparison.

Every entry maps a short name to a loader that returns a ``Track`` in FORWARD movie time:

* ``spots``: ID, FRAME (0..3999, real time), POSITION_X, POSITION_Y (pixels, x right, y DOWN), AREA (px^2)
* ``edges``: SPOT_SOURCE_ID -> SPOT_TARGET_ID with the source earlier in time
* ``level``: "cluster" (one object per thresholded region/aggregate), "cell" (one spot ~ one cell),
  or "mixed" (both kinds of objects in one graph)

To add a tracker (e.g. the improved detectors of experiments 11/12), write a loader that returns forward-time
spots/edges and add a ``TrackerSpec`` to ``REGISTRY``. Nothing else needs to change.
"""
from __future__ import annotations

import glob
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]               # .../experiments (worktree): dictytrack lives here
sys.path.insert(0, str(EXPERIMENTS))

# run outputs are DVC-tracked and live only in the MAIN clone
P = Path("/home/stvngo/research/dicty/experiments")
N_FRAMES = 4000

RUNS = {
    "replica": P / "02-akt-replica-20261205-1540/runs/20261205-154632-sw_m3",
    "A": P / "08-best-on-real-20261205-1910/runs/20261205-190226-timeconvol_log_r3_q3+aktgap",
    "B": P / "08-best-on-real-20261205-1910/runs/20261205-190226-timeconvol_hybrid99_log_big1000+aktgap",
    "2L300": Path(glob.glob(str(P / "10-two-level-tracker-20261206-0414/runs/*-timeconvol_A300"))[0]),
    "2L1000": Path(glob.glob(str(P / "10-two-level-tracker-20261206-0414/runs/*-timeconvol_A1000"))[0]),
}


@dataclass
class Track:
    spots: pd.DataFrame
    edges: pd.DataFrame
    level: str
    meta: dict = field(default_factory=dict)


def _clean(spots: pd.DataFrame, edges: pd.DataFrame, keep_linked_only: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    spots = spots[["ID", "FRAME", "POSITION_X", "POSITION_Y", "AREA"]].astype(
        {"ID": np.int64, "FRAME": np.int64, "POSITION_X": float, "POSITION_Y": float, "AREA": float})
    edges = edges[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]].astype(np.int64)
    ids = pd.Index(spots.ID)
    edges = edges[edges.SPOT_SOURCE_ID.isin(ids) & edges.SPOT_TARGET_ID.isin(ids)]
    if keep_linked_only:
        linked = pd.Index(edges.SPOT_SOURCE_ID).union(pd.Index(edges.SPOT_TARGET_ID))
        spots = spots[spots.ID.isin(linked)]
    # enforce source earlier in time
    fr = spots.set_index("ID").FRAME
    fs, ft = fr.reindex(edges.SPOT_SOURCE_ID).to_numpy(), fr.reindex(edges.SPOT_TARGET_ID).to_numpy()
    assert (fs < ft).all(), "edges must point forward in time"
    return spots.reset_index(drop=True), edges.reset_index(drop=True)


def load_trackmate() -> Track:
    from dictytrack.io import load_reference
    ref = load_reference("trial_5", time="forward", n_frames=N_FRAMES)
    n_all = len(ref.spots)
    s, e = _clean(ref.spots, ref.edges, keep_linked_only=True)
    return Track(s, e, "cluster", {"source": "results/trial_5 via dictytrack.io.load_reference (forward)",
                                   "n_spots_exported": n_all})


def load_replica() -> Track:
    d = RUNS["replica"]
    s, e = pd.read_parquet(d / "spots.parquet"), pd.read_parquet(d / "edges.parquet")
    n_all = len(s)
    s = s.assign(FRAME=N_FRAMES - 1 - s.FRAME)                     # TrackMate time-reversed numbering
    e = e.rename(columns={"SPOT_SOURCE_ID": "SPOT_TARGET_ID", "SPOT_TARGET_ID": "SPOT_SOURCE_ID"})
    s, e = _clean(s, e, keep_linked_only=True)
    return Track(s, e, "cluster", {"source": str(d), "n_detections_all": n_all})


def _load_fwd(key: str, level: str) -> Callable[[], Track]:
    def f() -> Track:
        d = RUNS[key]
        s, e = _clean(pd.read_parquet(d / "spots.parquet"), pd.read_parquet(d / "edges.parquet"), keep_linked_only=False)
        return Track(s, e, level, {"source": str(d)})
    return f


def _two_level_cells(key: str) -> Callable[[], Track]:
    def f() -> Track:
        d = RUNS[key]
        s, e = _clean(pd.read_parquet(d / "cells.parquet"), pd.read_parquet(d / "cell_edges.parquet"),
                      keep_linked_only=False)
        return Track(s, e, "cell", {"source": str(d) + " (cells.parquet, cell_edges.parquet)"})
    return f


def _two_level_clusters(key: str) -> Callable[[], Track]:
    def f() -> Track:
        d = RUNS[key]
        cl = pd.read_parquet(d / "clusters.parquet", columns=["FRAME", "NODE", "CLUSTER_ID", "POSITION_X", "POSITION_Y",
                                                               "N_PIXELS", "PERSISTENT"])
        s = pd.DataFrame({"ID": cl.NODE, "FRAME": cl.FRAME, "POSITION_X": cl.POSITION_X, "POSITION_Y": cl.POSITION_Y,
                          "AREA": cl.N_PIXELS.astype(float)})
        ce = pd.read_parquet(d / "cluster_edges.parquet")
        e = pd.DataFrame({"SPOT_SOURCE_ID": ce.SRC_NODE, "SPOT_TARGET_ID": ce.DST_NODE})
        s, e = _clean(s, e, keep_linked_only=False)
        return Track(s, e, "cluster", {"source": str(d) + " (clusters.parquet, cluster_edges.parquet)",
                                       "n_persistent_objects": int(cl.PERSISTENT.sum())})
    return f


@dataclass
class TrackerSpec:
    name: str            # short key used in tables / file names
    label: str           # legend label
    loader: Callable[[], Track]
    color: str
    level: str            # "cell" | "cluster" | "mixed" (must match the Track returned by the loader)
    ls: str = "-"
    default: bool = True  # included in the comparison figures


# Colours: categorical slots of the dataviz reference palette, fixed per tracker (never by rank).
# The replica shares TrackMate's hue (it reproduces it edge-for-edge) and is told apart by a dashed line.
REGISTRY: dict[str, TrackerSpec] = {s.name: s for s in [
    TrackerSpec("trackmate", "TrackMate trial_5 (ref.)", load_trackmate, "#257de0", "cluster"),
    TrackerSpec("replica", "TrackMate replica (exp 02)", load_replica, "#0e3d7e", "cluster", "--"),
    TrackerSpec("A", "A: LoG + Kalman/gap", _load_fwd("A", "cell"), "#f47230", "cell"),
    TrackerSpec("B", "B: hybrid (≥1000 px² + LoG)", _load_fwd("B", "mixed"), "#00b894", "mixed"),
    TrackerSpec("2L300_cells", "two-level cells (A300)", _two_level_cells("2L300"), "#008a17", "cell"),
    TrackerSpec("2L300_clusters", "two-level clusters ≥300 px²", _two_level_clusters("2L300"), "#ee7fac", "cluster"),
    TrackerSpec("2L1000_clusters", "two-level clusters ≥1000 px²", _two_level_clusters("2L1000"), "#6a4ce2", "cluster"),
    TrackerSpec("2L1000_cells", "two-level cells (A1000)", _two_level_cells("2L1000"), "#ec4647", "cell", default=False),
]}

DEFAULT = [k for k, s in REGISTRY.items() if s.default]


def load(name: str) -> Track:
    t = REGISTRY[name].loader()
    assert t.level == REGISTRY[name].level
    t.meta["name"] = name
    return t
