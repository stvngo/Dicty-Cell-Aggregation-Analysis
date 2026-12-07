"""Step 2: tune the relative cell cutoffs on exp 03's synthetic benchmarks (cell-level ground truth), then test
robustness to background changes that mimic 5_2 / 31_2 by adding them to the synthetic movies:
  clean     no change
  offset30  uniform +30 grey levels (31_2-like raised background)
  drift     second half of the movie: a broad spatial bump rising linearly to +60 grey levels (5_2-like brightening)
Detectors: Tracker A's absolute LoG (floor 40) vs the relative LoG; linking: AKT + gap closing for both (as Tracker A).
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "03-synthetic-benchmark-20261205-1552"))
from relative_detect import RelParams, detect_movie_cells
from dictytrack import detectors as D
from dictytrack.akt import AKTParams, track
from dictytrack.gt_metrics import score
from dictytrack.run import dump_json, provenance, run_dir
from pipeline import load_bench

B03 = HERE.parent / "03-synthetic-benchmark-20261205-1552/runs"
BENCHES = {"early": B03 / "20261205-181424-bench_early_s0", "full": B03 / "20261205-181234-bench_full_s0"}
KEYS = ["DET_recall", "DET_recall_dim", "DET_precision", "cells_per_spot", "LNK_acc", "FOLLOW_tracklet", "SWITCH_per100_tracklet", "IDF1_tracklet", "VEL5_err_med"]
AKT = AKTParams(allow_gap_closing=True, gap_max_distance=5.0, merge_max_distance=3.0, split_max_distance=3.0)


def perturb(movie, kind):
    m = movie.astype(np.float32)
    T, H, W = m.shape
    if kind == "offset30":
        m += 30
    elif kind == "drift":
        yy, xx = np.mgrid[0:H, 0:W]
        bump = np.exp(-(((xx - 0.6 * W) / (0.45 * W)) ** 2 + ((yy - 0.45 * H) / (0.45 * H)) ** 2))
        ramp = np.clip((np.arange(T) - T / 2) / (T / 2), 0, 1)
        m += 60 * ramp[:, None, None] * bump[None]
    return np.clip(np.round(m), 0, 255).astype(np.uint8)


def run(movie, det):
    T = movie.shape[0]
    if det[0] == "abs":
        sp = D.run_movie(D.log_blobs, movie, ((f, f) for f in range(T)), n_jobs=16, radius=3.0, min_quality=3.0, min_intensity=40)
        sp["AREA"] = np.pi * 9; sp["RADIUS"] = 3.0
    else:
        sp = detect_movie_cells(movie, det[1], n_jobs=16)
    ed = track(sp[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], AKT, log=lambda *a: None)
    return sp, ed[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]


def main():
    out = run_dir(HERE, "synth"); logf = open(out / "log.txt", "w")
    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    # first grid (3-6 x LoG noise, 1.5-3 x sigma) was far too strict: recall 0.30 vs 0.70 (dense phases inflate sigma)
    grid = [(0.5, 0.0), (0.5, 0.5), (1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.5, 0.5), (2.0, 0.5)]
    rows = []
    movies = {b: load_bench(p) for b, p in BENCHES.items()}
    # stage 1: tune on clean movies
    for b, (mv, gt, _) in movies.items():
        mv = np.asarray(mv[:])
        for det in [("abs", None)] + [(f"rel_snr{k}_c{c}", RelParams(k_snr=k, k_contrast=c)) for k, c in grid]:
            t0 = time.time(); sp, ed = run(mv, det); m = score(gt, sp, ed)
            rows.append({"stage": "tune", "bench": b, "perturb": "clean", "detector": det[0], "seconds": time.time() - t0, **{k: m[k] for k in KEYS}})
            log(rows[-1]); pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    tune = pd.DataFrame([r for r in rows if r["detector"] != "abs"])
    best = tune.groupby("detector").IDF1_tracklet.mean().idxmax()
    k_best = dict(zip([f"rel_snr{k}_c{c}" for k, c in grid], grid))[best]
    log(f"best relative setting (mean IDF1 over benchmarks): {best}")
    # stage 2: robustness to background changes
    for b, (mv, gt, _) in movies.items():
        mv = np.asarray(mv[:])
        for kind in ["offset30", "drift"]:
            pm = perturb(mv, kind)
            for det in [("abs", None), (best, RelParams(k_snr=k_best[0], k_contrast=k_best[1]))]:
                t0 = time.time(); sp, ed = run(pm, det); m = score(gt, sp, ed)
                rows.append({"stage": "robust", "bench": b, "perturb": kind, "detector": det[0], "seconds": time.time() - t0, **{k: m[k] for k in KEYS}})
                log(rows[-1]); pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
                if kind == "drift":  # drifted half only
                    T = pm.shape[0]; m2 = score(gt, sp, ed, frames=(T // 2, T))
                    rows.append({"stage": "robust", "bench": b, "perturb": "drift (2nd half only)", "detector": det[0], "seconds": np.nan, **{k: m2[k] for k in KEYS}})
                    log(rows[-1]); pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    df = pd.DataFrame(rows)
    with open(out / "table.md", "w") as fh:
        for (st, b), g in df.groupby(["stage", "bench"], sort=False):
            fh.write(f"### {st} / {b}\n\n" + g.set_index(["perturb", "detector"])[KEYS].round(3).to_markdown() + "\n\n")
    dump_json({"provenance": provenance(), "grid": grid, "best": best}, out / "summary.json")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
