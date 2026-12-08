"""Two-level DIC tracking of one movie (exp 16). usage: run_real.py MOVIE_DIC [--tag TAG] [--rel-dark-min 0.08] [--noise combined]
Writes runs/<ts>-<movie>[-tag]/: clusters/cluster_edges/cells/cell_edges/events.parquet (exp 10 layout, forward time,
pixel coordinates), labels.npz, tracks.parquet (per cell track: duration, net displacement, STATIONARY flag as exp 12),
summary.json, spots_vs_time.png, speeds.csv, tails_f*.png."""
import argparse, glob, sys, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "12-track-filters-dic-20261207-0040")); sys.path.insert(0, str(HERE.parent / "14-brightfield-detection-20261207-0225"))
from dic_track import DICParams, run, load_exclude
import two_level as TL
import importlib.util as _ilu   # exp 14's speeds() (loaded by path: exp 10 also has a run_real.py on sys.path)
_spec = _ilu.spec_from_file_location("e14_run_real", HERE.parent / "14-brightfield-detection-20261207-0225" / "run_real.py")
_e14 = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_e14); speeds14 = _e14.speeds
from dictytrack.intrinsic import describe
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
E14 = {"5_1_dic": "5_1_timeconvol", "5_2_dic": "5_2_timeconvol", "31_2_dic": "31_2_timeconvol"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("movie"); ap.add_argument("--tag", default="")
    ap.add_argument("--rel-dark-min", type=float, default=0.08); ap.add_argument("--noise", default="combined"); ap.add_argument("--n-jobs", type=int, default=14)
    a = ap.parse_args()
    p = DICParams(noise=a.noise, rel_dark_min=a.rel_dark_min)
    out = run_dir(HERE, a.movie + (f"-{a.tag}" if a.tag else "")); logf = open(out / "log.txt", "w")
    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    t0 = time.time(); res = run(a.movie, p, n_jobs=a.n_jobs, log=log); log(f"tracked in {time.time() - t0:.0f}s")
    TL.save(res, out); np.savez_compressed(out / "labels.npz", labels=res["labels"])
    cells, ce = res["cells"], res["cell_edges"]
    T = load_movie(a.movie).shape[0]
    # detections per frame vs exp 14
    R14 = [r for r in sorted(glob.glob(str(HERE.parent / f"14-*/runs/*-{E14[a.movie]}"))) if "superseded" not in r][-1]
    s14 = pd.read_parquet(R14 + "/spots.parquet", columns=["FRAME"])
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=110)
    ax.plot(s14.groupby("FRAME").size(), color="k", lw=.8, label="exp 14 (spatial noise unit, no masks)")
    ax.plot(cells.groupby("FRAME").size(), label="exp 16 cells outside clusters (all)")
    if "RULE" in cells:
        ax.plot(cells[cells.RULE == "temporal"].groupby("FRAME").size(), lw=.8, label="  of which added by the temporal-noise rule")
    ncl = res["clusters"].groupby("FRAME").size().reindex(range(T), fill_value=0)
    a2 = ax.twinx(); a2.plot(ncl.index, ncl.values, color="C3", lw=.7); a2.set_ylabel("cluster objects", color="C3")
    ax.set_xlabel("frame"); ax.set_ylabel("cell detections / frame"); ax.legend(fontsize=7, loc="upper right"); ax.set_title(f"{a.movie}: detections per frame", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "spots_vs_time.png"); plt.close(fig)
    # speeds (5-frame displacement on one-in/one-out chains), exp 14 vs exp 16
    win = [(0, T // 3), (T // 3, 2 * T // 3), (2 * T // 3, T)]; sv = []
    e14 = pd.read_parquet(R14 + "/edges.parquet"); sp14 = pd.read_parquet(R14 + "/spots.parquet")
    for name, (s_, e_) in [("exp 16", (cells, ce)), ("exp 14", (sp14, e14))]:
        v = speeds14(s_, e_)
        for lo, hi in win:
            x = v[(v.FRAME >= lo) & (v.FRAME < hi)].speed_um_min
            sv.append({"tracks": name, "frames": f"{lo}-{hi}", "median_um_min": float(x.median()), "p90_um_min": float(x.quantile(.9)), "n": len(x)})
    sv = pd.DataFrame(sv); sv.to_csv(out / "speeds.csv", index=False); log(sv.round(3).to_string())
    # tracklets (one-in/one-out chains), stationary flags and tail images (tracklets.py)
    from tracklets import tracklets as _tl, table as _tab, tails as _tails
    st_ = _tl(cells, ce); tracks = _tab(st_); tracks.to_parquet(out / "tracklets.parquet"); cl = res["clusters"]
    _tails(st_, a.movie, out, res["labels"])
    ev = res["events"]
    summ = {"provenance": provenance(), "movie": a.movie, "params": p.to_dict(), "seconds": time.time() - t0, "exp14_run": R14,
            "cells": describe(cells, ce), "cell_spots_by_rule": cells.RULE.value_counts().to_dict() if "RULE" in cells else None,
            "cluster_objects": len(cl), "cluster_lineages": int(cl.CLUSTER_ID.nunique()) if len(cl) else 0,
            "persistent_cluster_lineages": int(cl[cl.PERSISTENT].CLUSTER_ID.nunique()) if len(cl) else 0,
            "events": ev.EVENT.value_counts().to_dict(), "tracklets": len(tracks), "stationary_tracklets": int(tracks.stationary.sum()),
            "stationary_spot_frac": float(tracks[tracks.stationary].n.sum() / max(tracks.n.sum(), 1)), "speeds": sv.to_dict("records")}
    dump_json(summ, out / "summary.json"); log({k: v for k, v in summ.items() if k not in ("provenance", "params", "speeds")})


if __name__ == "__main__":
    main()
