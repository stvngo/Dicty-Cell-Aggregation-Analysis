"""TrackMate-replica baselines on synthetic benchmarks, scored against cell ground truth.

usage: python baselines.py <bench run dir> [<bench run dir> ...] [--thresholds 60 80 99] [--reverse99]

For every benchmark and configuration: exact TrackMate threshold detector -> AREA >= 19 ->
AKT replica (gap closing off, merge/split <= 3 px), written to
runs/<ts>-baselines/<bench>/<config>/{spots,edges}.parquet (forward time), and scored with
dictytrack.gt_metrics over the whole movie and per phase. Writes results.csv (long) and
table.md in the run dir.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.gt_metrics import HEADLINE, GTParams, score  # noqa: E402
from dictytrack.io import save_tracking  # noqa: E402
from dictytrack.run import dump_json, provenance, run_dir  # noqa: E402
from pipeline import EXP, load_bench, trackmate_baseline  # noqa: E402


def phases(p: dict, T: int) -> dict:
    out = {"all": None}
    if p["u_stream"] <= 1:
        a, b = int(round(p["u_stream"] * T)), int(round(p["u_cluster"] * T))
        out.update({"single": (0, a), "stream": (a, b), "cluster": (b, T)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("benches", nargs="+")
    ap.add_argument("--thresholds", nargs="+", type=float, default=[60, 80, 99])
    ap.add_argument("--reverse99", action="store_true", help="also track thr 99 on the time-reversed stack")
    a = ap.parse_args()
    out = run_dir(EXP, "baselines")
    logf = open(out / "log.txt", "w")

    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()

    dump_json(provenance({"benches": a.benches, "thresholds": a.thresholds, "gt_params": GTParams().to_dict()}),
              out / "summary.json")
    rows = []
    for b in a.benches:
        b = Path(b)
        movie, gt, p = load_bench(b)
        movie = movie[:]                                       # into memory for the worker pool
        T = movie.shape[0]
        name = b.name.split("-", 2)[-1]
        configs = [(f"thr{int(t)}", t, False) for t in a.thresholds]
        if a.reverse99:
            configs.append(("thr99_reversed", 99.0, True))
        for cname, thr, rev in configs:
            t0 = time.time()
            log(f"[{name}] {cname}")
            tr = trackmate_baseline(movie, thr, reverse=rev, log=log)
            save_tracking(tr, out / name / cname)
            for ph, fr in phases(p, T).items():
                r = score(gt, tr.spots, tr.edges, frames=fr)
                rows.append({"bench": name, "config": cname, "phase": ph, **{k: v for k, v in r.items() if k != "frames"}})
            log(f"  scored in {time.time() - t0:.0f}s: " + json.dumps({k: round(rows[-len(phases(p, T))][k], 3)
                                                                       for k in ["DET_recall", "DET_precision", "LNK_acc", "FOLLOW_tracklet"]}))
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    with open(out / "table.md", "w") as fh:
        for (bn, ph), g in df.groupby(["bench", "phase"], sort=False):
            t = g.set_index("config")[["n_spots"] + HEADLINE].T
            fh.write(f"\n### {bn} / {ph}\n\n" + t.to_markdown(floatfmt=".3f") + "\n")
    log(open(out / "table.md").read())
    print(out)


if __name__ == "__main__":
    main()
