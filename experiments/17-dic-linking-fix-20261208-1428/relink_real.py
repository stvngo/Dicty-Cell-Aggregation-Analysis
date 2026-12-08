"""Re-link exp 16's DIC cell detections with a linking variant (exp 17). Detections, clusters and cluster labels are
exp 16's, unchanged (read from its latest run of the movie; exp 16 is not modified).
usage: relink_real.py MOVIE_DIC VARIANT
Writes runs/<ts>-<movie>-<variant>/ in exp 16's layout (cells, cell_edges, events, clusters, cluster_edges parquet,
tracklets.parquet) + link_stats.json, tails_f*.png, speeds.csv, so exp 16's render_dic.py can render it."""
import glob, json, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
E16 = HERE.parent / "16-dic-tracking-20261208-0213"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(E16))
from variants import VARIANTS
from dic_track import DICParams
import two_level as TL
from tracklets import tracklets, table, tails
import importlib.util as _ilu
_s = _ilu.spec_from_file_location("e14_run_real", HERE.parent / "14-brightfield-detection-20261207-0225" / "run_real.py")
_e14 = _ilu.module_from_spec(_s); _s.loader.exec_module(_e14)
from dictytrack.akt import track
from dictytrack.run import dump_json, provenance, run_dir


def link_stats(cells, ce, T):
    p = cells.set_index("ID"); a, b = p.reindex(ce.SPOT_SOURCE_ID), p.reindex(ce.SPOT_TARGET_ID)
    L = np.hypot(b.POSITION_X.to_numpy() - a.POSITION_X.to_numpy(), b.POSITION_Y.to_numpy() - a.POSITION_Y.to_numpy())
    f = a.FRAME.to_numpy(); out = {}
    for lo, hi in [(0, 300), (300, 1000), (1000, 2000), (2000, T)]:
        w = (f >= lo) & (f < hi)
        out[f"{lo}-{hi}"] = {"links": int(w.sum()), "gt10px_per1000": round(1000 * float((L[w] > 10).mean()), 3), "gt30px": int((L[w] > 30).sum())}
    out["all"] = {"links": len(L), "gt10px": int((L > 10).sum()), "gt30px": int((L > 30).sum()), "max": float(np.nanmax(L))}
    return out


def main():
    movie, vname = sys.argv[1], sys.argv[2]; prm = VARIANTS[vname]
    R16 = Path(sorted(glob.glob(str(E16 / f"runs/*-{movie}")))[-1])
    out = run_dir(HERE, f"{movie}-{vname}"); t0 = time.time()
    cells = pd.read_parquet(R16 / "cells.parquet").drop(columns=["CELL_TRACK_ID"], errors="ignore")
    clusters = pd.read_parquet(R16 / "clusters.parquet"); labels = np.load(R16 / "labels.npz")["labels"]; T = labels.shape[0]
    ce = track(cells[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], prm, log=lambda *a: None)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]
    tp = DICParams().tl()
    cells, c_ev = TL.cell_events(cells, ce, labels, clusters, tp)
    cl_ev = pd.read_parquet(R16 / "events.parquet"); cl_ev = cl_ev[cl_ev.EVENT.str.startswith("CLUSTER")]
    events = pd.concat([cl_ev, c_ev], ignore_index=True).sort_values(["FRAME", "EVENT"]).reset_index(drop=True)
    cells.to_parquet(out / "cells.parquet"); ce.to_parquet(out / "cell_edges.parquet"); events.to_parquet(out / "events.parquet")
    for f in ["clusters.parquet", "cluster_edges.parquet"]: shutil.copy(R16 / f, out / f)
    st = tracklets(cells, ce); tb = table(st); tb.to_parquet(out / "tracklets.parquet")
    tails(st, movie, out, labels, frames=[40, 250, T // 2, 5 * T // 6])
    v = _e14.speeds(cells, ce); sv = []
    for lo, hi in [(0, 300), (300, T // 3), (T // 3, 2 * T // 3), (2 * T // 3, T)]:
        x = v[(v.FRAME >= lo) & (v.FRAME < hi)].speed_um_min
        sv.append({"frames": f"{lo}-{hi}", "median_um_min": float(x.median()), "p90_um_min": float(x.quantile(.9)), "p99_um_min": float(x.quantile(.99)), "n": len(x)})
    pd.DataFrame(sv).to_csv(out / "speeds.csv", index=False)
    res = {"provenance": provenance(), "movie": movie, "variant": vname, "akt": prm.to_dict(), "exp16_run": str(R16), "seconds": time.time() - t0,
           "links": link_stats(cells, ce, T), "tracklets": len(tb), "tracklet_len_median": float(tb.dur.median()),
           "spots_on_tracklets_ge_100": float(tb[tb.dur >= 100].n.sum() / tb.n.sum()), "stationary_tracklets": int(tb.stationary.sum()),
           "events": events.EVENT.value_counts().to_dict(), "speeds": sv}
    dump_json(res, out / "link_stats.json"); print(json.dumps({k: res[k] for k in ["movie", "variant", "links", "tracklet_len_median", "spots_on_tracklets_ge_100"]}))


if __name__ == "__main__":
    main()
