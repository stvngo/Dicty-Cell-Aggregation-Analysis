"""TrackMate-equivalent tracking (exp 01 detector + exp 02 AKT replica settings) of a new movie.

Same protocol as trial_5: threshold detector at 99 on the time-convolved movie, AREA >= 19, Advanced Kalman
Tracker (radius 5/5, max gap 30, no gap closing, merge/split 3 px) run on the TIME-REVERSED stack.
Outputs (run dir): spots.parquet / edges.parquet in tracking (reversed) time, spots_forward.csv /
edges_forward.csv in real movie time (edge source earlier in real time), summary.json, screenshots.
usage: run_movie.py MOVIE_NAME [--threshold 99]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.akt import AKTParams, track
from dictytrack.intrinsic import describe
from dictytrack.io import Tracking, load_movie
from dictytrack.run import dump_json, provenance, run_dir
from dictytrack.trackmate_detector import detect_movie
from dictytrack import viz

EXP = Path(__file__).resolve().parent
PARAMS = AKTParams(kalman_radius=5, initial_radius=5, max_frame_gap=30, allow_gap_closing=False,
                   merge_max_distance=3, split_max_distance=3)

class Reversed:
    def __init__(self, m): self.m, self.T = m, m.shape[0]
    def __getitem__(self, f): return self.m[self.T - 1 - f]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("movie"); ap.add_argument("--threshold", type=float, default=99)
    a = ap.parse_args()
    out = run_dir(EXP, f"{a.movie}_thr{a.threshold:g}")
    mov = load_movie(a.movie); T = mov.shape[0]
    t0 = time.time()
    det = detect_movie(mov, ((T - 1 - f, f) for f in range(T)), threshold=a.threshold, workdir=out / "java")
    det = det[det.AREA >= 19 - 1e-6].reset_index(drop=True)
    t1 = time.time()
    edges = track(det, PARAMS, print)
    t2 = time.time()
    det.to_parquet(out / "spots.parquet"); edges.to_parquet(out / "edges.parquet")
    fw = det.copy(); fw["FRAME"] = T - 1 - fw.FRAME
    fw.drop(columns=["KEY", "BORDER"]).to_csv(out / "spots_forward.csv", index=False)
    edges.rename(columns={"SPOT_SOURCE_ID": "SPOT_TARGET_ID", "SPOT_TARGET_ID": "SPOT_SOURCE_ID"})[
        ["SPOT_SOURCE_ID", "SPOT_TARGET_ID", "LINK_COST", "STAGE"]].to_csv(out / "edges_forward.csv", index=False)
    intr = describe(det, edges)
    per = det.groupby(det.FRAME // 500).size().div(500).round(1).to_dict()
    dump_json({"provenance": provenance(), "movie": a.movie, "threshold": a.threshold, "params": PARAMS.to_dict(),
               "seconds_detect": t1 - t0, "seconds_track": t2 - t1, "spots_per_frame_by_500_tracking_time": per,
               "intrinsic": intr}, out / "summary.json")
    linked = set(edges.SPOT_SOURCE_ID) | set(edges.SPOT_TARGET_ID)
    tr = Tracking(det[det.ID.isin(linked)], edges, {})
    rm = Reversed(mov)
    for f in [0, T // 2, T - 1]:
        viz.full_frame(rm, f, None, tr, out / f"full_f{f}.png", title=f"{a.movie} tracking frame {f} (movie frame {T-1-f})")
    print(a.movie, f"detect {t1-t0:.0f}s track {t2-t1:.0f}s", intr)

if __name__ == "__main__":
    main()
