"""Finish runs/*-real-* whose last step (DIC support split by rule) crashed on a duplicate RULE column (first launch of
run_real.py, 2026-12-07 15:44): read the saved spots and the matching exp 12 DIC-check run, write dic_by_rule.csv and
complete summary.json. Same computation as the end of run_real.py."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dictytrack.io import load_movie
from dictytrack.run import dump_json
rows = []
for R in sorted(glob.glob(str(HERE / "runs/*-real-*-rho*"))):
    name = Path(R).name; movie, rho = name.split("-real-")[1].rsplit("-rho", 1)
    d = sorted(glob.glob(str(HERE / f"runs/*-{movie}-crowd_rho{rho}")))[-1]
    T = load_movie(movie).shape[0]
    s = pd.read_parquet(d + "/spot_scores.parquet")
    e = np.linspace(0, T, 4).astype(int); labels = [f"{e[i]}-{e[i + 1]}" for i in range(3)]
    s["WINDOW"] = pd.cut(s.FRAME, e, right=False, labels=labels)
    tab = s.groupby(["WINDOW", "RULE"], observed=True).agg(spots=("ID", "size"), dic_supported=("SUPPORTED", "mean")).round(3)
    nf = s.groupby("WINDOW", observed=True).FRAME.nunique()
    tab["spots_per_sampled_frame"] = (tab.spots / nf.reindex(tab.index.get_level_values(0)).to_numpy()).round(1)
    tab.to_csv(Path(R) / "dic_by_rule.csv")
    summ = json.load(open(Path(R) / "summary.json"))
    summ["dic_run"] = d; summ["dic_by_rule"] = tab.reset_index().astype({"WINDOW": str}).to_dict("records")
    summ["dic_overall"] = float(s.SUPPORTED.mean()); dump_json(summ, Path(R) / "summary.json")
    for (w, r), x in tab.iterrows():
        rows.append({"movie": movie, "rho": int(rho), "frames": w, "rule": r, **x.to_dict()})
    for w, g in s.groupby("WINDOW", observed=True):
        rows.append({"movie": movie, "rho": int(rho), "frames": w, "rule": "ALL", "spots": len(g), "dic_supported": round(g.SUPPORTED.mean(), 3),
                     "spots_per_sampled_frame": round(len(g) / g.FRAME.nunique(), 1)})
    rows.append({"movie": movie, "rho": int(rho), "frames": "all", "rule": "ALL", "spots": len(s), "dic_supported": round(s.SUPPORTED.mean(), 3),
                 "spots_per_sampled_frame": round(len(s) / s.FRAME.nunique(), 1)})
df = pd.DataFrame(rows); df.to_csv(HERE / "runs/dic_by_rule_all.csv", index=False)
print(df.to_string())
