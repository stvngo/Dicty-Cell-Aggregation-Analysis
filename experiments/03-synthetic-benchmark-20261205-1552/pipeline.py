"""Shared helpers of exp 03: load a synthetic benchmark run, and the TrackMate-replica baseline
(threshold detector -> AREA filter -> Advanced Kalman Tracker replica)."""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.akt import AKTParams, track  # noqa: E402
from dictytrack.io import Tracking  # noqa: E402
from dictytrack.trackmate_detector import detect_movie  # noqa: E402

EXP = Path(__file__).resolve().parent
REPLICA_AKT = dict(allow_gap_closing=False, merge_max_distance=3, split_max_distance=3)


def load_bench(run: Path):
    run = Path(run)
    movie = np.load(run / "movie.npy", mmap_mode="r")
    gt = pd.read_parquet(run / "gt.parquet")
    params = json.loads((run / "params.json").read_text())
    return movie, gt, params


def trackmate_baseline(movie: np.ndarray, threshold: float = 99.0, min_area: float = 19.0, reverse: bool = False,
                       akt: dict | None = None, log=print) -> Tracking:
    """Exact TrackMate threshold detector + AREA filter + AKT replica, returned in FORWARD time.
    reverse=True tracks the time-reversed stack like trial_5 and converts back."""
    T = movie.shape[0]
    t0 = time.time()
    pairs = [(T - 1 - f, f) for f in range(T)] if reverse else [(f, f) for f in range(T)]
    with tempfile.TemporaryDirectory(prefix="exp03_det_") as wd:
        det = detect_movie(movie, pairs, threshold=threshold, workdir=wd)
    n_all = len(det)
    det = det[det.AREA >= min_area - 1e-6].reset_index(drop=True)
    log(f"  detect thr={threshold} rev={reverse}: {n_all} components, {len(det)} with AREA>={min_area} ({time.time() - t0:.0f}s)")
    p = AKTParams(**{**REPLICA_AKT, **(akt or {})})
    edges = track(det[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], p, log=lambda *a: None)
    log(f"  AKT: {len(edges)} edges ({time.time() - t0:.0f}s)")
    spots = det[["ID", "FRAME", "POSITION_X", "POSITION_Y", "AREA", "RADIUS", "QUALITY"]].copy()
    edges = edges[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]].copy()
    if reverse:
        spots["FRAME"] = T - 1 - spots.FRAME
        edges = edges.rename(columns={"SPOT_SOURCE_ID": "SPOT_TARGET_ID", "SPOT_TARGET_ID": "SPOT_SOURCE_ID"})[
            ["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]
    return Tracking(spots, edges, {"threshold": threshold, "min_area": min_area, "reverse": reverse, "akt": p.to_dict()})
