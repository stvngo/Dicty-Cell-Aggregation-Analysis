"""Run the background-relative detectors on a real movie (forward time).

usage: run_real.py MOVIE [--k-snr 0.5] [--k-contrast 0.0] [--cluster-delta 85] [--min-area 300]
Writes runs/<ts>-real-<movie>-snr<k>_c<c>/:
  A_rel/{spots,edges}.parquet       relative LoG cells everywhere + AKT with gap closing (Tracker A's linker)
  two_level_rel/{clusters,cluster_edges,cells,cell_edges,events}.parquet + labels.npz   (exp 10 structure)
  summary.json, spots_vs_time.png
"""
import argparse, sys, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "10-two-level-tracker-20261206-0414"))
from relative_detect import RelParams, detect_movie_cells, run_two_level
from dictytrack.akt import AKTParams, track
from dictytrack.intrinsic import describe
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
from two_level import save

AKT = AKTParams(allow_gap_closing=True, gap_max_distance=5.0, merge_max_distance=3.0, split_max_distance=3.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("movie")
    ap.add_argument("--k-snr", type=float, default=0.5); ap.add_argument("--k-contrast", type=float, default=0.0)
    ap.add_argument("--cluster-delta", type=float, default=85.0); ap.add_argument("--min-area", type=int, default=300)
    ap.add_argument("--abs-floor", type=float, default=0.0)
    a = ap.parse_args()
    p = RelParams(k_snr=a.k_snr, k_contrast=a.k_contrast, cluster_delta=a.cluster_delta, cluster_min_area=a.min_area,
                  abs_floor=a.abs_floor)
    out = run_dir(HERE, f"real-{a.movie}-snr{a.k_snr:g}_c{a.k_contrast:g}" + (f"_floor{a.abs_floor:g}" if a.abs_floor > 0 else "")); logf = open(out / "log.txt", "w")
    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    mov = load_movie(a.movie); T = mov.shape[0]
    t0 = time.time()
    sp = detect_movie_cells(mov, p)
    ed = track(sp[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], AKT, log=lambda *x: None)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]
    (out / "A_rel").mkdir(); sp.to_parquet(out / "A_rel/spots.parquet"); ed.to_parquet(out / "A_rel/edges.parquet")
    t1 = time.time(); log(f"A_rel: {len(sp)} spots, {len(ed)} links in {t1 - t0:.0f}s")
    res = run_two_level(mov, p, log=log)
    save(res, out / "two_level_rel"); np.savez_compressed(out / "two_level_rel/labels.npz", labels=res["labels"])
    t2 = time.time()
    ev = res["events"]; cl = res["clusters"]
    summ = {"provenance": provenance(), "movie": a.movie, "params": p.to_dict(), "seconds_A_rel": t1 - t0, "seconds_two_level": t2 - t1,
            "A_rel": describe(sp, ed),
            "two_level_rel": {"cluster_objects": len(cl), "cluster_lineages": int(cl.CLUSTER_ID.nunique()),
                              "persistent_lineages": int(cl[cl.PERSISTENT].CLUSTER_ID.nunique()), "cell_spots": len(res["cells"]),
                              "events": ev.EVENT.value_counts().to_dict()}}
    # comparison with the absolute Tracker A run of the same movie (exp 08), if present
    tag = "timeconvol" if a.movie == "timeconvol" else a.movie
    import glob
    cand = [r for r in sorted(glob.glob(str(HERE.parent / f"08-*/runs/*-{tag}_log_r3_q3+aktgap"))) if a.movie != "timeconvol" or "-timeconvol_log" in r]
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=110)
    ax.plot(sp.groupby("FRAME").size(), label="relative LoG (this exp)")
    ax.plot(res["cells"].groupby("FRAME").size(), label="two-level relative: cells outside clusters", lw=1)
    if cand:
        absA = pd.read_parquet(cand[-1] + "/spots.parquet", columns=["FRAME"])
        ax.plot(absA.groupby("FRAME").size(), label="absolute LoG (Tracker A, exp 08)", color="k", lw=1)
        summ["absolute_A_spots"] = len(absA)
    ax.set_xlabel("movie frame"); ax.set_ylabel("spots per frame"); ax.legend(fontsize=7); ax.set_title(f"{a.movie}: detections per frame", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "spots_vs_time.png"); plt.close(fig)
    dump_json(summ, out / "summary.json"); log({k: v for k, v in summ.items() if k != "provenance"})


if __name__ == "__main__":
    main()
