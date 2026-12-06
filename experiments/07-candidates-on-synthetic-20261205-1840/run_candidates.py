"""Score candidate trackers (detector x linker) on exp 03's synthetic benchmarks against cell-level truth.

usage: run_candidates.py BENCH_RUN_DIR [BENCH_RUN_DIR ...] [--only NAME ...] [--jobs 16]
Writes runs/<ts>-cands/<bench>/<candidate>/{spots,edges}.parquet (forward time) and results.csv / table.md.
The TrackMate replica (thr 99) is included as the baseline.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03-synthetic-benchmark-20261205-1552"))
from dictytrack import detectors as D
from dictytrack.akt import AKTParams, track
from dictytrack.gt_metrics import GTParams, score
from dictytrack.io import save_tracking, Tracking
from dictytrack.linkers import laptrack_link
from dictytrack.run import dump_json, provenance, run_dir
from pipeline import load_bench, trackmate_baseline

EXP = Path(__file__).resolve().parent
REPLICA = dict(allow_gap_closing=False, merge_max_distance=3.0, split_max_distance=3.0)
GAPC = dict(allow_gap_closing=True, gap_max_distance=5.0, merge_max_distance=3.0, split_max_distance=3.0)


def hybrid(img, frame, thr=99, big=200, r=3.0, q=3.0, floor=40):
    """thr-99 components with AREA >= big (clusters) + LoG spots outside them (single cells)."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(img > thr, structure=D.ST4)
    comp = D.threshold_components(img, frame, thr, min_area=big)
    cl = np.isin(lab, [l for l in range(1, n + 1)]) if len(comp) else np.zeros_like(img, bool)
    if len(comp):
        sizes = ndi.sum_labels(np.ones_like(lab), lab, np.arange(1, n + 1))
        cl = np.isin(lab, np.nonzero(sizes >= big)[0] + 1)
    lg = D.log_blobs(img, frame, r, q, floor)
    xi = np.clip(np.round(lg.POSITION_X).astype(int), 0, img.shape[1] - 1)
    yi = np.clip(np.round(lg.POSITION_Y).astype(int), 0, img.shape[0] - 1)
    lg = lg[~cl[yi, xi]]
    return pd.concat([comp, lg], ignore_index=True)


DETECTORS = {
    "log_r3_q3": (D.log_blobs, dict(radius=3.0, min_quality=3.0, min_intensity=40)),
    "log_r3_q5": (D.log_blobs, dict(radius=3.0, min_quality=5.0, min_intensity=50)),
    "log_r2.5_q3": (D.log_blobs, dict(radius=2.5, min_quality=3.0, min_intensity=40)),
    "ws_t60": (D.threshold_watershed, dict(thr=60, sigma=1.5, h=4.0, min_area=8)),
    "ws_t80": (D.threshold_watershed, dict(thr=80, sigma=1.5, h=4.0, min_area=8)),
    "hybrid99_log": (hybrid, dict()),
    "hybrid99_log_big500": (hybrid, dict(big=500)),
    "hybrid99_log_big1000": (hybrid, dict(big=1000)),
    "hybrid99_log_big2000": (hybrid, dict(big=2000)),
}
LINKERS = {
    "akt": lambda s: track(s, AKTParams(**REPLICA), log=lambda *a: None)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]],
    "aktgap": lambda s: track(s, AKTParams(**GAPC), log=lambda *a: None)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]],
    "lap": lambda s: laptrack_link(s, link_r=5, gap_r=5, gap_frames=5, merge_r=3, split_r=3),
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("benches", nargs="+")
    ap.add_argument("--only", nargs="*"); ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    out = run_dir(EXP, "cands"); logf = open(out / "log.txt", "w")
    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    dump_json(provenance({"benches": a.benches, "detectors": {k: v[1] for k, v in DETECTORS.items()},
                          "linkers": list(LINKERS), "gt_params": GTParams().to_dict()}), out / "summary.json")
    rows = []
    for b in map(Path, a.benches):
        movie, gt, _ = load_bench(b); movie = np.asarray(movie[:]); T = movie.shape[0]
        name = b.name.split("-", 2)[-1]
        cands = [("TM_replica_thr99", None, None)] + [(f"{d}+{l}", d, l) for d in DETECTORS for l in LINKERS]
        if a.only:
            cands = [c for c in cands if c[0] in a.only or c[0] == "TM_replica_thr99"]
        dets = {}
        for cname, dname, lname in cands:
            t0 = time.time()
            if dname is None:
                tr = trackmate_baseline(movie, 99.0, log=lambda *x: None)
                spots, edges = tr.spots, tr.edges
            else:
                if dname not in dets:
                    fn, kw = DETECTORS[dname]
                    s = D.run_movie(fn, movie, ((f, f) for f in range(T)), n_jobs=a.jobs, **kw)
                    s["AREA"] = s.AREA.astype(float).fillna(np.pi * 9)
                    s["RADIUS"] = np.sqrt(s.AREA / np.pi)
                    dets[dname] = s
                spots = dets[dname]
                edges = LINKERS[lname](spots[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]])
            el = time.time() - t0
            save_tracking(Tracking(spots, edges, {}), out / name / cname)
            m = score(gt, spots, edges)
            m.update(bench=name, cand=cname, seconds=el, n_spots=len(spots), n_edges=len(edges))
            rows.append(m)
            log(f"[{name}] {cname:28s} {el:5.0f}s DETrec={m['DET_recall']:.3f} dim={m['DET_recall_dim']:.3f} "
                f"P={m['DET_precision']:.3f} c/spot={m['cells_per_spot']:.2f} LNK={m['LNK_acc']:.3f} "
                f"FOLLOW={m['FOLLOW_tracklet']:.3f} SW/100={m['SWITCH_per100_tracklet']:.2f} "
                f"IDF1={m['IDF1_tracklet']:.3f} VEL5cov={m['VEL5_cov']:.3f} VEL5err={m['VEL5_err_med']:.3f}")
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    df = pd.DataFrame(rows)
    keys = ["DET_recall", "DET_recall_dim", "DET_precision", "cells_per_spot", "LNK_acc", "LNK_follow_all",
            "FOLLOW_tracklet", "SWITCH_per100_tracklet", "IDF1_tracklet", "VEL5_cov", "VEL5_err_med", "VEL5_speed_ratio_med"]
    with open(out / "table.md", "w") as fh:
        for bname, g in df.groupby("bench"):
            fh.write(f"### {bname}\n\n" + g.set_index("cand")[keys].round(3).to_markdown() + "\n\n")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
