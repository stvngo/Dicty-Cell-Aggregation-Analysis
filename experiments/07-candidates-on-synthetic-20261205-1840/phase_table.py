"""Per-phase scores (single / stream / cluster) of selected candidates on the full benchmark."""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03-synthetic-benchmark-20261205-1552"))
from dictytrack.gt_metrics import score_dir
from pipeline import load_bench
run, bench = Path(sys.argv[1]), Path(sys.argv[2])
_, gt, p = load_bench(bench); T = int(gt.FRAME.max()) + 1
a, b = int(round(p["u_stream"] * T)), int(round(p["u_cluster"] * T))
keys = ["DET_recall", "DET_precision", "cells_per_spot", "LNK_acc", "FOLLOW_tracklet", "SWITCH_per100_tracklet", "IDF1_tracklet", "VEL5_cov", "VEL5_err_med"]
rows = []
for cand in sys.argv[3:]:
    for ph, fr in [("single", (0, a)), ("stream", (a, b)), ("cluster", (b, T))]:
        m = score_dir(gt, run / bench.name.split("-", 2)[-1] / cand, frames=fr)
        rows.append({"cand": cand, "phase": ph, **{k: m[k] for k in keys}})
df = pd.DataFrame(rows)
df.to_csv(run / "phase_table_full.csv", index=False)
for ph, g in df.groupby("phase", sort=False):
    print(f"\n### {ph}\n" + g.drop(columns="phase").set_index("cand").round(3).to_markdown())
