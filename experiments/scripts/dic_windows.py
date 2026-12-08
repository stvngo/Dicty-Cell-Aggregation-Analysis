"""Compare DIC/c1 support and spots per frame by time window across detectors (reads exp 12 run_dic_check outputs).
usage: dic_windows.py TRACKER_NAME [TRACKER_NAME ...]"""
import glob, sys, pandas as pd
WIN = {"timeconvol": [(0, 4000), (0, 1250), (1250, 4000)], "5_1_timeconvol": [(0, 4000), (0, 2000), (2000, 4000)],
       "5_2_timeconvol": [(0, 4000), (0, 2400), (2400, 3100), (3100, 4000)], "31_2_timeconvol": [(0, 2964), (0, 1750), (1750, 2964)]}
E12 = "/home/stvngo/research/dicty/experiments/12-track-filters-dic-20261207-0040/runs"
rows = []
for m, ws in WIN.items():
    for t in sys.argv[1:]:
        r = [x for x in sorted(glob.glob(f"{E12}/*-{m}-{t}")) if "superseded" not in x]
        if not r: continue
        s = pd.read_parquet(r[-1] + "/spot_scores.parquet")
        for lo, hi in ws:
            w = s[(s.FRAME >= lo) & (s.FRAME < hi)]
            rows.append({"movie": m, "frames": f"{lo}-{hi}", "tracker": t, "spots/fr": round(len(w) / max(w.FRAME.nunique(), 1)), "DIC": round(w.SUPPORTED.mean(), 3)})
df = pd.DataFrame(rows)
print(df.pivot_table(index=["movie", "frames"], columns="tracker", values=["DIC", "spots/fr"], sort=False).to_string())
