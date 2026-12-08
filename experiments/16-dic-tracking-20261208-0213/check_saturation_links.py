"""Two checks prompted by the user's review of the exp 16 videos (2026-12-08):
(a) Early frames of 5_1 / 5_2 miss cells in the bright centre: is the camera near saturation there? Per frame (every
    10 for the first 800, then every 200): max, 99.9th percentile, fraction of pixels within 2% of the max value
    reached anywhere in the movie, and in the central 200 px; plus detections per frame in the centre vs periphery.
(b) Long straight link lines: where do links longer than 10 px come from? Link length vs frame gap, and per frame
    window. Uses the latest main run of each movie."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
out = run_dir(HERE, "check_saturation_links"); res = {}
for m in ["5_1_dic", "5_2_dic", "31_2_dic"]:
    mv = load_movie(m); T = mv.shape[0]
    fr = list(range(0, 800, 10)) + list(range(800, T, 200))
    gmax = max(int(np.asarray(mv[f]).max()) for f in fr[::4])
    rows = []
    for f in fr:
        a = np.asarray(mv[f]); c = a[156:356, 156:356]
        rows.append({"FRAME": f, "max": int(a.max()), "p999": float(np.percentile(a, 99.9)), "centre_median": float(np.median(c)),
                     "frac_near_max": float((a >= 0.98 * gmax).mean()), "centre_frac_near_max": float((c >= 0.98 * gmax).mean())})
    sat = pd.DataFrame(rows); sat.to_csv(out / f"saturation_{m}.csv", index=False)
    R = sorted(glob.glob(str(HERE / f"runs/*-{m}")))[-1]
    cells = pd.read_parquet(R + "/cells.parquet", columns=["ID", "FRAME", "POSITION_X", "POSITION_Y"]); ce = pd.read_parquet(R + "/cell_edges.parquet")
    centre = cells.POSITION_X.between(156, 356) & cells.POSITION_Y.between(156, 356)
    dens = pd.DataFrame({"centre_per_1000px2": cells[centre].groupby("FRAME").size() / 40.0,
                         "periph_per_1000px2": cells[~centre].groupby("FRAME").size() / ((512 * 512 - 40000) / 1000)})
    dens.to_csv(out / f"density_{m}.csv")
    p = cells.set_index("ID")
    a, b = p.reindex(ce.SPOT_SOURCE_ID), p.reindex(ce.SPOT_TARGET_ID)
    L = pd.DataFrame({"len": np.hypot(b.POSITION_X.to_numpy() - a.POSITION_X.to_numpy(), b.POSITION_Y.to_numpy() - a.POSITION_Y.to_numpy()),
                      "gap": b.FRAME.to_numpy() - a.FRAME.to_numpy(), "frame": a.FRAME.to_numpy()})
    L["win"] = pd.cut(L.frame, [0, 300, 1000, 2000, T], right=False)
    long_ = L[L.len > 10]
    res[m] = {"global_max_sampled": gmax, "links": len(L), "links_gt10px": len(long_), "links_gt30px": int((L.len > 30).sum()),
              "gap_of_links_gt10px": long_.gap.value_counts().head(5).to_dict(),
              "frac_links_gt10px_by_window": {str(k): round(float(v), 5) for k, v in L.groupby("win", observed=True).len.apply(lambda x: float((x > 10).mean())).items()},
              "sat_first_frames": sat.head(3).round(4).to_dict("records"), "sat_frame_800": sat[sat.FRAME == 800].round(4).to_dict("records"),
              "density_first_50_vs_400_600": {"centre": [float(dens.centre_per_1000px2.iloc[:50].mean()), float(dens.centre_per_1000px2.iloc[400:600].mean())],
                                              "periph": [float(dens.periph_per_1000px2.iloc[:50].mean()), float(dens.periph_per_1000px2.iloc[400:600].mean())]}}
    print(m, {k: (str(v)) for k, v in res[m].items()}, flush=True)
dump_json({"provenance": provenance(), **res}, out / "summary.json")
