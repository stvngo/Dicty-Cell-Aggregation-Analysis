"""Crowding-adaptive detection on a real movie + AKT with gap closing (Tracker A's linker), then exp 12's DIC check
(written into THIS experiment's runs/, exp 12 is not modified) and a per-rule DIC comparison.

usage: run_real.py MOVIE [--rho 3] [--n-jobs 8]
Writes runs/<ts>-real-<movie>-rho<r>/: spots.parquet (RULE = strict | crowded), edges.parquet, summary.json,
spots_vs_time.png, overlay_f<frame>.png (fluorescence | brightfield; green = strict rule, magenta = added by crowding),
and runs/<ts>-<movie>-crowd_rho<r>/ (exp 12 DIC check outputs).
"""
import argparse, glob, json, runpy, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from crowding import CrowdParams, detect_movie
from dictytrack.akt import AKTParams, track
from dictytrack.intrinsic import describe
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir

AKT = AKTParams(allow_gap_closing=True, gap_max_distance=5.0, merge_max_distance=3.0, split_max_distance=3.0)
BF = {"timeconvol": "c1", "5_1_timeconvol": "5_1_dic", "5_2_timeconvol": "5_2_dic", "31_2_timeconvol": "31_2_dic"}
E12 = HERE.parent / "12-track-filters-dic-20261207-0040"


def dic_check(movie, name, spots, edges):
    """Run exp 12's run_dic_check.py unchanged, but with its run directory redirected into this experiment."""
    import dictytrack.run as R
    orig = R.run_dir
    R.run_dir = lambda _here, nm: orig(HERE, nm)
    argv = sys.argv
    sys.argv = ["run_dic_check.py", movie, name, str(spots), str(edges)]
    sys.path.insert(0, str(E12))
    try:
        runpy.run_path(str(E12 / "run_dic_check.py"), run_name="__main__")
    finally:
        sys.argv = argv; R.run_dir = orig
    return sorted(glob.glob(str(HERE / "runs" / f"*-{movie}-{name}")))[-1]


def overlay(mov, bf, sp, f, out, h=70, cx=256, cy=256):
    w = sp[(sp.FRAME == f) & sp.POSITION_X.between(cx - h, cx + h) & sp.POSITION_Y.between(cy - h, cy + h)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.6), dpi=110)
    b = np.asarray(bf[f]).astype(float); lo, hi = np.percentile(b, [1, 99])
    for ax, img, kw in [(axs[0], np.asarray(mov[f]), dict(vmin=0, vmax=255)), (axs[1], b, dict(vmin=lo, vmax=hi))]:
        ax.imshow(img, cmap="gray", **kw)
        for rule, c, mk in [("strict", "#2bd65a", "o"), ("crowded", "#ff2bd6", "s")]:
            q = w[w.RULE == rule]
            ax.plot(q.POSITION_X, q.POSITION_Y, mk, mfc="none", mec=c, ms=7, mew=1.1, ls="none",
                    label=f"{'strict rule (exp 11)' if rule == 'strict' else 'added by crowding'}: {len(q)}")
        ax.set_xlim(cx - h, cx + h); ax.set_ylim(cy + h, cy - h); ax.set_xticks([]); ax.set_yticks([])
    axs[0].set_title(f"fluorescence frame {f}", fontsize=9); axs[1].set_title("brightfield / DIC, same frame", fontsize=9)
    axs[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(out / f"overlay_f{f}.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("movie"); ap.add_argument("--rho", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=8)
    a = ap.parse_args()
    p = CrowdParams(rho=a.rho, crowd_from="strict")
    out = run_dir(HERE, f"real-{a.movie}-rho{a.rho}"); logf = open(out / "log.txt", "w")
    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    mov = load_movie(a.movie); T = mov.shape[0]
    sp = detect_movie(mov, p, n_jobs=a.n_jobs); log(f"detected {len(sp)} spots, {(sp.RULE == 'crowded').mean():.3f} from the crowding rule")
    ed = track(sp[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], AKT, log=lambda *x: None)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]
    sp.to_parquet(out / "spots.parquet"); ed.to_parquet(out / "edges.parquet"); log(f"linked {len(ed)}")
    # detections per frame vs the strict rule (exp 11) and Tracker A (exp 08)
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=110)
    ax.plot(sp.groupby("FRAME").size(), label=f"crowding rho={a.rho} (this exp)")
    ax.plot(sp[sp.RULE == "strict"].groupby("FRAME").size(), label="of which strict rule (exp 11 combined)", lw=1)
    cand = [r for r in sorted(glob.glob(str(HERE.parent / f"08-*/runs/*-{a.movie}_log_r3_q3+aktgap"))) if a.movie != "timeconvol" or "-timeconvol_log" in r]
    if cand:
        ax.plot(pd.read_parquet(cand[-1] + "/spots.parquet", columns=["FRAME"]).groupby("FRAME").size(), color="k", lw=.8, label="absolute LoG (Tracker A, exp 08)")
    ax.set_xlabel("movie frame"); ax.set_ylabel("spots per frame"); ax.legend(fontsize=7); ax.set_title(f"{a.movie}: detections per frame", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "spots_vs_time.png"); plt.close(fig)
    bf = load_movie(BF[a.movie])
    for f in [T // 8, T // 3, 2 * T // 3]:
        overlay(mov, bf, sp, f, out)
    summ = {"provenance": provenance(), "movie": a.movie, "params": p.to_dict(), "frac_crowded": float((sp.RULE == "crowded").mean()),
            "intrinsic": describe(sp, ed)}
    dump_json(summ, out / "summary.json")
    # DIC check (exp 12 code), then split support by rule and time window
    d = dic_check(a.movie, f"crowd_rho{a.rho}", out / "spots.parquet", out / "edges.parquet")
    s = pd.read_parquet(d + "/spot_scores.parquet")
    if "RULE" not in s:   # exp 12 keeps every spot column, so RULE is normally already there
        s = s.merge(sp[["ID", "RULE"]], on="ID")
    edges_t = np.linspace(0, T, 4).astype(int)
    s["WINDOW"] = pd.cut(s.FRAME, edges_t, right=False, labels=[f"{edges_t[i]}-{edges_t[i + 1]}" for i in range(3)])
    tab = s.groupby(["WINDOW", "RULE"], observed=True).agg(spots=("ID", "size"), dic_supported=("SUPPORTED", "mean")).round(3)
    nf = s.groupby("WINDOW", observed=True).FRAME.nunique()
    tab["spots_per_sampled_frame"] = (tab.spots / nf.reindex(tab.index.get_level_values(0)).to_numpy()).round(1)
    tab.to_csv(out / "dic_by_rule.csv"); log(tab.to_string())
    summ["dic_run"] = d; summ["dic_by_rule"] = tab.reset_index().astype({"WINDOW": str}).to_dict("records")
    summ["dic_overall"] = float(s.SUPPORTED.mean())
    dump_json(summ, out / "summary.json"); log(f"overall DIC support {summ['dic_overall']:.3f}")


if __name__ == "__main__":
    main()
