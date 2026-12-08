"""Sweep of the contrast floor for the temporal-unit additions of the combined rule (exp 16): spots per frame from the
spatial rule and added by the temporal rule, in dense / streaming / sparse frames of each movie (masks applied)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from dic_track import DICParams, detect_cells, load_exclude
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
out = run_dir(HERE, "floor_sweep"); rows = []
cases = [("5_1_dic", 400, "dense"), ("5_2_dic", 400, "dense"), ("31_2_dic", 300, "dense"), ("5_1_dic", 2000, "streams"), ("5_2_dic", 1900, "streams"),
         ("31_2_dic", 1500, "streams"), ("5_1_dic", 3800, "sparse"), ("5_2_dic", 3600, "sparse"), ("31_2_dic", 2850, "sparse")]
for m, f, kind in cases:
    st = np.asarray(load_movie(m)[f - 1:f + 2]); ex = load_exclude(m)
    d = detect_cells(st, f, DICParams(noise="combined", rel_dark_min=0.0))
    xi = np.clip(d.POSITION_X.round().astype(int), 0, 511); yi = np.clip(d.POSITION_Y.round().astype(int), 0, 511); d = d[~ex[yi, xi]]
    sp = d[d.RULE == "spatial"]; t = d[d.RULE == "temporal"]
    for fl in [0.0, 0.04, 0.06, 0.08, 0.10, 0.12]:
        rows.append({"movie": m, "frame": f, "kind": kind, "floor": fl, "spatial": len(sp), "added": int((t.FIELD_DARK >= fl).sum())})
df = pd.DataFrame(rows); df["added_over_spatial"] = (df.added / df.spatial).round(2)
tab = df.pivot_table(index=["kind", "movie", "frame", "spatial"], columns="floor", values="added", sort=False)
print(tab.to_string()); df.to_csv(out / "floor_sweep.csv", index=False); (out / "floor_sweep.md").write_text(tab.to_markdown())
dump_json({"provenance": provenance()}, out / "summary.json")
