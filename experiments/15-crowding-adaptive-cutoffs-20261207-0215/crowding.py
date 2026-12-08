"""Crowding-adaptive detection cutoffs (experiment 15).

Problem tackled (open direction 3, 2026-12-07): exp 11's strict rule (relative k_snr 1.5 / k_contrast 1.0 AND floor 40)
fixes raised / textured backgrounds, but in the DENSE single-cell carpet it drops ~30% of cells that are as
DIC-supported as the ones it keeps (Capture 4 frames 0-1250: dropped ~54% vs kept ~48%), and synthetic dense-phase
recall falls from 0.70 to 0.56. Cause: crowded cells inflate the per-frame noise estimate, so "k x noise" becomes too
strict there -- while texture is a minor problem where cells cover the field.

Rule: compute a PERMISSIVE candidate set P (Tracker A: absolute LoG, quality > 3, smoothed intensity > 40) and the STRICT
set S (exp 11 combined rule). Crowding of a permissive candidate = number of P candidates within `radius` px. Output =
S  U  {p in P : crowding(p) >= rho}, with duplicates (< `dedup` px from an S spot) removed. Where cells are dense the
permissive rule applies; where they are sparse (texture-dominated) the strict rule applies.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "11-background-relative-detection-20261207-0018"))
from dictytrack import detectors as D  # noqa: E402
from relative_detect import RelParams, detect_cells  # noqa: E402


@dataclass
class CrowdParams:
    rho: int = 8              # permissive candidates within `radius` px needed to count as crowded
    radius: float = 16.0
    dedup: float = 2.0
    strict_k_snr: float = 1.5
    strict_k_contrast: float = 1.0
    strict_floor: float = 40.0
    perm_quality: float = 3.0
    perm_floor: float = 40.0
    crowd_from: str = "strict"  # count neighbours among STRICT detections ("permissive" = first version: texture itself
                                # creates crowded permissive candidates, so the rule re-admitted texture -- superseded)

    def to_dict(self):
        return asdict(self)


def detect_frame(img: np.ndarray, frame: int, p: CrowdParams) -> pd.DataFrame:
    S, _ = detect_cells(img, frame, RelParams(k_snr=p.strict_k_snr, k_contrast=p.strict_k_contrast, abs_floor=p.strict_floor))
    P = D.log_blobs(img, frame, 3.0, p.perm_quality, p.perm_floor)
    S = S.assign(RULE="strict")
    if len(P) == 0:
        return S
    pp = P[["POSITION_X", "POSITION_Y"]].to_numpy()
    if p.crowd_from == "strict":
        ss = S[["POSITION_X", "POSITION_Y"]].to_numpy()
        crowd = np.array([len(x) for x in cKDTree(ss).query_ball_point(pp, r=p.radius)]) if len(ss) else np.zeros(len(pp), int)
    else:
        crowd = np.array([len(x) - 1 for x in cKDTree(pp).query_ball_point(pp, r=p.radius)])
    add = P[crowd >= p.rho].assign(CROWDING=crowd[crowd >= p.rho], RULE="crowded")
    if len(S) and len(add):
        d, _ = cKDTree(S[["POSITION_X", "POSITION_Y"]].to_numpy()).query(add[["POSITION_X", "POSITION_Y"]].to_numpy())
        add = add[d >= p.dedup]
    return pd.concat([S, add], ignore_index=True)


def _worker(args):
    imgs, frames, p = args
    return pd.concat([detect_frame(i, f, p) for i, f in zip(imgs, frames)], ignore_index=True)


def detect_movie(movie, p: CrowdParams, n_jobs: int = 16) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    T = movie.shape[0]
    chunks = [list(range(i, min(i + 25, T))) for i in range(0, T, 25)]
    dfs = []
    with ProcessPoolExecutor(n_jobs) as ex:
        for b in range(0, len(chunks), n_jobs):
            dfs += list(ex.map(_worker, [([np.asarray(movie[f]) for f in c], c, p) for c in chunks[b:b + n_jobs]]))
    df = pd.concat(dfs, ignore_index=True)
    df.insert(0, "ID", np.arange(len(df), dtype=np.int64))
    df["RADIUS"] = 3.0; df["AREA"] = np.pi * 9
    return df
