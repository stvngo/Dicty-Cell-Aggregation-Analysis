"""Temporal-background detection on a real movie + AKT linking (Tracker A's linker), then exp 12's DIC check and a
window comparison with Tracker A (absolute) and exp 11's combined rule.

usage: run_real.py MOVIE [--window 301] [--k-snr 1.5] [--k-contrast 1.0] [--abs-floor 0]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from temporal_bg import TBParams, detect_movie
from dictytrack.akt import AKTParams, track
from dictytrack.intrinsic import describe
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir

AKT = AKTParams(allow_gap_closing=True, gap_max_distance=5.0, merge_max_distance=3.0, split_max_distance=3.0)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("movie"); ap.add_argument("--window", type=int, default=301)
    ap.add_argument("--k-snr", type=float, default=1.5); ap.add_argument("--k-contrast", type=float, default=1.0)
    ap.add_argument("--abs-floor", type=float, default=0.0)
    a = ap.parse_args()
    p = TBParams(window=a.window, k_snr=a.k_snr, k_contrast=a.k_contrast, abs_floor=a.abs_floor)
    tag = f"W{a.window}_snr{a.k_snr:g}_c{a.k_contrast:g}" + (f"_floor{a.abs_floor:g}" if a.abs_floor > 0 else "")
    out = run_dir(HERE, f"real-{a.movie}-{tag}"); logf = open(out / "log.txt", "w")
    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    mov = load_movie(a.movie)
    sp = detect_movie(mov, p, log=log)
    ed = track(sp[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], AKT, log=lambda *x: None)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]
    sp.to_parquet(out / "spots.parquet"); ed.to_parquet(out / "edges.parquet")
    dump_json({"provenance": provenance(), "movie": a.movie, "params": p.to_dict(), "intrinsic": describe(sp, ed)}, out / "summary.json")
    log(f"linked: {len(ed)} links")
    # exp 12's DIC check, run unchanged but with its run directory redirected into THIS experiment (the first runs wrote
    # into exp 12's runs/ and were moved here afterwards; exp 12 itself is not modified)
    import runpy, dictytrack.run as R
    e12 = HERE.parent / "12-track-filters-dic-20261207-0040"; orig = R.run_dir; argv = sys.argv
    R.run_dir = lambda _h, nm: orig(HERE, nm); sys.argv = ["run_dic_check.py", a.movie, f"temporalbg_{tag}", str(out / "spots.parquet"), str(out / "edges.parquet")]
    sys.path.insert(0, str(e12))
    try:
        runpy.run_path(str(e12 / "run_dic_check.py"), run_name="__main__")
    finally:
        R.run_dir = orig; sys.argv = argv
    log("DIC check done")

if __name__ == "__main__":
    main()
