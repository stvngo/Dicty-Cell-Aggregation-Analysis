"""Score exp 16's detector against the user's labels from label_kit.html (exp 16).
usage: score_labels.py LABELS.json CROPS.json
Per crop marked done: TP = markers not marked wrong (unsure counted apart), FP = wrong, FN = missed cells added.
Reports precision and recall by movie x phase, precision by detection rule (spatial unit = exp 14, temporal unit =
added by the crowding-proof rule), and the counts with 'unsure' treated as wrong (lower bound)."""
import json, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dictytrack.run import dump_json, provenance, run_dir
lab = json.loads(Path(sys.argv[1]).read_text()); lab = lab.get("labels", lab)
crops = json.loads(Path(sys.argv[2]).read_text())["crops"]
rows, rr = [], []
for c in crops:
    l = lab.get(c["id"])
    if not l or not l.get("done"): continue
    st = l.get("state", {})
    for i, x, y in c["dets"]:
        s = st.get(str(i), "ok"); rr.append({"movie": c["movie"], "phase": c["phase"], "rule": c["rules"].get(str(i), "?"), "label": s})
    n = len(c["dets"]); w = sum(v == "wrong" for v in st.values()); u = sum(v == "unsure" for v in st.values()); a = len(l.get("added", []))
    rows.append({"crop": c["id"], "movie": c["movie"], "phase": c["phase"], "markers": n, "wrong": w, "unsure": u, "missed": a})
df = pd.DataFrame(rows)
if df.empty: sys.exit("no crops marked done")
g = df.groupby(["movie", "phase"], sort=False)[["markers", "wrong", "unsure", "missed"]].sum()
g["precision"] = ((g.markers - g.wrong - g.unsure) / (g.markers - g.unsure)).round(3)
g["precision_unsure_as_wrong"] = ((g.markers - g.wrong - g.unsure) / g.markers).round(3)
g["recall"] = ((g.markers - g.wrong - g.unsure) / (g.markers - g.wrong - g.unsure + g.missed)).round(3)
r = pd.DataFrame(rr); pr = r.groupby(["phase", "rule"]).label.value_counts().unstack(fill_value=0)
out = run_dir(HERE, "score_labels")
g.to_csv(out / "by_movie_phase.csv"); pr.to_csv(out / "by_rule.csv"); df.to_csv(out / "by_crop.csv", index=False)
print(g.to_string()); print(); print(pr.to_string())
dump_json({"provenance": provenance(), "labels_file": sys.argv[1], "crops_file": sys.argv[2], "by_movie_phase": g.reset_index().to_dict("records")}, out / "summary.json")
