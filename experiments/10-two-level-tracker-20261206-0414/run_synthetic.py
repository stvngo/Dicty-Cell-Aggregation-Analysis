"""Score the two-level tracker on exp 03's synthetic benchmarks (cell-level ground truth) and validate its
JOIN events. Reads (does not modify) exp 07's results for the TrackMate replica / Tracker A / Tracker B rows.

usage: run_synthetic.py [--min-areas 300 1000]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "03-synthetic-benchmark-20261205-1552"))
from two_level import TwoLevelParams, as_spot_graph, run, save
from dictytrack.gt_metrics import score
from dictytrack.run import dump_json, provenance, run_dir
from pipeline import load_bench

BENCH = HERE.parent / "03-synthetic-benchmark-20261205-1552/runs"
BENCHES = {"bench_early_s0": BENCH / "20261205-181424-bench_early_s0", "bench_full_s0": BENCH / "20261205-181234-bench_full_s0"}
EXP07 = HERE.parent / "07-candidates-on-synthetic-20261205-1840/runs"
KEYS = ["DET_recall", "DET_recall_dim", "DET_precision", "cells_per_spot", "LNK_acc", "FOLLOW_tracklet",
        "SWITCH_per100_tracklet", "IDF1_tracklet", "VEL5_cov", "VEL5_err_med"]


def join_validation(res, gt, labels, after=5, match_r=3.0):
    """For JOIN events: is the true cell behind the track end inside a cluster mask `after` frames later?
    For LOST ends: how many were actually cells entering a cluster (missed joins)?"""
    ev, cells = res["events"], res["cells"].set_index("ID")
    T = labels.shape[0]
    g = {f: d for f, d in gt.groupby("FRAME")}
    out = {}
    for kind in ["JOIN", "LOST"]:
        e = ev[ev.EVENT == kind]
        ok = n = 0
        for sid in e.CELL_SPOT_ID:
            s = cells.loc[sid]; f = int(s.FRAME)
            d = g.get(f)
            if d is None:
                continue
            dist, j = cKDTree(d[["X_OBS", "Y_OBS"]].to_numpy()).query([s.POSITION_X, s.POSITION_Y])
            if dist > match_r:
                continue
            cell = d.CELL_ID.iat[j]
            f2 = min(f + after, T - 1)
            row = g[f2][g[f2].CELL_ID == cell]
            if len(row) == 0:
                continue
            x, y = int(round(row.X_OBS.iat[0])), int(round(row.Y_OBS.iat[0]))
            if 0 <= x < labels.shape[2] and 0 <= y < labels.shape[1]:
                lab = labels[f2, max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]
                ok += int((lab > 0).any()); n += 1
        out[f"{kind}_n_matched"] = n
        out[f"{kind}_cell_in_cluster_after_{after}f"] = ok / n if n else np.nan
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--min-areas", nargs="+", type=int, default=[300, 1000])
    a = ap.parse_args()
    out = run_dir(HERE, "synthetic"); logf = open(out / "log.txt", "w")
    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    rows, jv = [], []
    for bname, bdir in BENCHES.items():
        movie, gt, prm = load_bench(bdir); movie = np.asarray(movie[:]); T = movie.shape[0]
        phases = {"all": None}
        if prm.get("u_stream", 2) <= 1:
            s_, c_ = int(round(prm["u_stream"] * T)), int(round(prm["u_cluster"] * T))
            phases.update({"single": (0, s_), "stream": (s_, c_), "cluster": (c_, T)})
        for ma in a.min_areas:
            p = TwoLevelParams(cluster_min_area=ma)
            log(f"[{bname}] two-level min_area={ma}")
            t0 = time.time(); res = run(movie, p, log=log); el = time.time() - t0
            save(res, out / bname / f"two_level_A{ma}")
            v = join_validation(res, gt, res["labels"]); v.update(bench=bname, min_area=ma,
                                                                  **res["events"].EVENT.value_counts().to_dict())
            jv.append(v); log(f"  join validation: {v}")
            for je in [False, True]:
                sp, ed = as_spot_graph(res, join_edges=je)
                for ph, fr in phases.items():
                    m = score(gt, sp, ed, frames=fr)
                    rows.append({"bench": bname, "phase": ph, "cand": f"two_level_A{ma}" + ("+joinlinks" if je else ""),
                                 "seconds": el, **{k: m[k] for k in KEYS}})
        # reference rows from exp 07 (scored again here per phase, same metric code)
        for cand, run_name in [("TM_replica_thr99", "20261205-182524-cands"), ("A: log_r3_q3+aktgap", "20261205-182524-cands"),
                               ("B: hybrid99_log_big1000+aktgap", "20261205-185417-cands")]:
            d = EXP07 / run_name / bname / cand.split(": ")[-1]
            if not d.exists():
                continue
            sp, ed = pd.read_parquet(d / "spots.parquet"), pd.read_parquet(d / "edges.parquet")
            for ph, fr in phases.items():
                m = score(gt, sp, ed, frames=fr)
                rows.append({"bench": bname, "phase": ph, "cand": cand, "seconds": np.nan, **{k: m[k] for k in KEYS}})
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    df = pd.DataFrame(rows); pd.DataFrame(jv).to_csv(out / "join_validation.csv", index=False)
    with open(out / "table.md", "w") as fh:
        for (b, ph), g in df.groupby(["bench", "phase"], sort=False):
            fh.write(f"### {b} / {ph}\n\n" + g.set_index("cand")[KEYS].round(3).to_markdown() + "\n\n")
        fh.write("### JOIN validation\n\n" + pd.DataFrame(jv).round(3).to_markdown(index=False) + "\n")
    dump_json(provenance({"min_areas": a.min_areas, "params": TwoLevelParams().to_dict()}), out / "summary.json")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
