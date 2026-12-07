"""Loading movies and TrackMate reference tracks.

Conventions used across all experiments
---------------------------------------
* Spot tables have at least: ID, FRAME, POSITION_X, POSITION_Y (pixels, image coords,
  y down), AREA (px^2). Optional: TRACK_ID, QUALITY, RADIUS, MEAN_INTENSITY.
* Edge tables have: SPOT_SOURCE_ID, SPOT_TARGET_ID (source is earlier in *the time
  direction the table is expressed in*).
* trial_5 was tracked by TrackMate on the TIME-REVERSED time-convolved stack. Its CSVs
  are therefore in "tracking time" (frame f of the CSV == frame N-1-f of the movie).
  `load_reference(..., time="tracking")` returns them untouched (what TrackMate saw);
  `time="forward"` un-reverses FRAME and swaps source/target, matching the analysis
  notebooks (edge-features-3 cell 1).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

REPO = Path(__file__).resolve().parents[2]
DATA_RAW = REPO / "data" / "raw"
CACHE = REPO / "experiments" / "_cache"

MOVIES = {
    # name: (file, description)
    "timeconvol": ("highdensity_timeconvol.tif", "Capture 4 pos 1, c0 convolved over time (trial_5 input)"),
    "c1": ("Capture 4 - Position 1_XY1694558559_Z0_T0000_C1.tif", "Capture 4 pos 1, c1 (no wave; trial_4 input after inversion)"),
    "5_1": ("5_1.tif", "movie 5_1 fluorescence"),
    "5_1_dic": ("5_1_DIC.tif", "movie 5_1 DIC"),
    "5_1_timeconvol": ("5_1_time_convolution.tif", "movie 5_1 time-convolved"),
    "5_2": ("5_2.tif", "movie 5_2 fluorescence"),
    "5_2_dic": ("5_2_DIC.tif", "movie 5_2 DIC"),
    "5_2_timeconvol": ("5_2_time_convolution.tif", "movie 5_2 time-convolved"),
    "31_2": ("31_2.tif", "movie 31_2 fluorescence"),
    "31_2_dic": ("31_2_DIC.tif", "movie 31_2 DIC"),
    "31_2_timeconvol": ("31_2_time_convolution.tif", "movie 31_2 time-convolved (added 2026-12-06)"),
}

UM_PER_PX = 3.731309
SEC_PER_FRAME = 15.0


def movie_path(name: str) -> Path:
    return DATA_RAW / MOVIES[name][0]


def load_movie(name: str, memmap: bool = True) -> np.ndarray:
    """Return the movie as a (T, Y, X) array. Memory-mapped when the TIFF allows it."""
    p = movie_path(name)
    if memmap:
        try:
            return tifffile.memmap(p, mode="r")
        except Exception:
            pass
    return tifffile.imread(p)


def read_trackmate_csv(path: Path) -> pd.DataFrame:
    """TrackMate CSV exports carry 4 header rows (key, name, short name, units)."""
    return pd.read_csv(path, header=0, skiprows=[1, 2, 3], low_memory=False)


@dataclass
class Tracking:
    spots: pd.DataFrame  # indexed by nothing; column ID unique
    edges: pd.DataFrame  # SPOT_SOURCE_ID, SPOT_TARGET_ID (+ optional extras)
    meta: dict

    def summary(self) -> dict:
        s, e = self.spots, self.edges
        indeg = e.SPOT_TARGET_ID.value_counts()
        outdeg = e.SPOT_SOURCE_ID.value_counts()
        fr = s.set_index("ID").FRAME
        gaps = fr.loc[e.SPOT_TARGET_ID].to_numpy() - fr.loc[e.SPOT_SOURCE_ID].to_numpy()
        return {
            "n_spots": int(len(s)),
            "n_edges": int(len(e)),
            "n_frames_with_spots": int(s.FRAME.nunique()),
            "spots_per_frame_mean": float(s.groupby("FRAME").size().mean()),
            "n_merges(in>=2)": int((indeg >= 2).sum()),
            "n_splits(out>=2)": int((outdeg >= 2).sum()),
            "edges_with_gap>1": int((gaps > 1).sum()),
            "max_gap": int(gaps.max()) if len(gaps) else 0,
            "n_tracks": int(s.TRACK_ID.nunique()) if "TRACK_ID" in s else None,
        }


def load_reference(trial: str = "trial_5", time: str = "tracking", n_frames: int | None = None,
                   use_cache: bool = True) -> Tracking:
    """Load TrackMate spots/edges CSVs of a trial.

    time="tracking": as TrackMate produced them (reversed stack for trial_5).
    time="forward": real movie time (only differs for time-reversed trials).
    """
    assert time in {"tracking", "forward"}
    CACHE.mkdir(parents=True, exist_ok=True)
    cs, ce = CACHE / f"{trial}_spots.parquet", CACHE / f"{trial}_edges.parquet"
    if use_cache and cs.exists() and ce.exists():
        spots, edges = pd.read_parquet(cs), pd.read_parquet(ce)
    else:
        d = REPO / "results" / trial
        prefix = {"trial_5": "highdensity", "trial_4": "Capture 4 - Position 1_XY1694558559_Z0_T0000"}[trial]
        spots = read_trackmate_csv(d / f"{prefix}_spots.csv")
        edges = read_trackmate_csv(d / f"{prefix}_edges.csv")
        keep_s = [c for c in ["ID", "TRACK_ID", "QUALITY", "POSITION_X", "POSITION_Y", "FRAME", "RADIUS",
                              "AREA", "PERIMETER", "CIRCULARITY", "SOLIDITY", "MEAN_INTENSITY_CH1",
                              "TOTAL_INTENSITY_CH1", "MIN_INTENSITY_CH1", "MAX_INTENSITY_CH1",
                              "ELLIPSE_MAJOR", "ELLIPSE_MINOR"] if c in spots]
        spots = spots[keep_s].copy()
        spots["ID"] = spots.ID.astype(np.int64)
        spots["FRAME"] = spots.FRAME.astype(np.int64)
        keep_e = [c for c in ["TRACK_ID", "SPOT_SOURCE_ID", "SPOT_TARGET_ID", "LINK_COST", "EDGE_TIME"] if c in edges]
        edges = edges[keep_e].copy()
        edges["SPOT_SOURCE_ID"] = edges.SPOT_SOURCE_ID.astype(np.int64)
        edges["SPOT_TARGET_ID"] = edges.SPOT_TARGET_ID.astype(np.int64)
        spots.to_parquet(cs)
        edges.to_parquet(ce)
    reversed_ = trial == "trial_5"
    if time == "forward" and reversed_:
        if n_frames is None:
            raise ValueError("n_frames is needed to un-reverse trial_5")
        spots = spots.copy()
        edges = edges.copy()
        spots["FRAME"] = n_frames - 1 - spots.FRAME
        edges = edges.rename(columns={"SPOT_SOURCE_ID": "SPOT_TARGET_ID", "SPOT_TARGET_ID": "SPOT_SOURCE_ID"})
    return Tracking(spots, edges, {"trial": trial, "time": time, "time_reversed_tracking": reversed_})


def save_tracking(tr: Tracking, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tr.spots.to_parquet(out_dir / "spots.parquet")
    tr.edges.to_parquet(out_dir / "edges.parquet")


def load_tracking(out_dir: Path) -> Tracking:
    return Tracking(pd.read_parquet(out_dir / "spots.parquet"), pd.read_parquet(out_dir / "edges.parquet"),
                    {"path": str(out_dir)})
