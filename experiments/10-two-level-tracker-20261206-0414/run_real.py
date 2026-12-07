"""Run the two-level tracker on a real movie (forward time) and write outputs, event statistics and screenshots.

usage: run_real.py MOVIE [--min-area 300]   (MOVIE: timeconvol | 5_1_timeconvol | 5_2_timeconvol)
Outputs in runs/<ts>-<movie>_A<min_area>/: clusters / cluster_edges / cells / cell_edges / events parquet,
labels.npz (cluster label stack, uint16), summary.json, events_vs_time.png, panel_mf*.png.
For `timeconvol`, also checks that cluster objects coincide with TrackMate trial_5 spots of the same size.
"""
import argparse, sys, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from two_level import TwoLevelParams, run, save
from dictytrack.io import load_movie, load_reference
from dictytrack.run import dump_json, provenance, run_dir


def colour(i):
    return plt.cm.tab20((int(i) * 7) % 20)


def panel(mov, res, f, center, path, half=96, tail=40, ev_window=20):
    cl, cells, ce, ev = res["clusters"], res["cells"], res["cell_edges"], res["events"]
    cx, cy = center
    fig, ax = plt.subplots(figsize=(7, 7), dpi=110)
    ax.imshow(np.asarray(mov[f]), cmap="gray", vmin=0, vmax=255)
    vis = cl[(cl.FRAME == f) & cl.POSITION_X.between(cx - half, cx + half) & cl.POSITION_Y.between(cy - half, cy + half)]
    for _, r in vis.iterrows():
        if len(r.POLY_X):
            ax.fill(np.r_[r.POLY_X, r.POLY_X[0]], np.r_[r.POLY_Y, r.POLY_Y[0]], fc="none", ec=colour(r.CLUSTER_ID),
                    lw=1.4, ls="-" if r.PERSISTENT else ":")
            ax.text(r.POSITION_X, r.POSITION_Y, f"C{r.CLUSTER_ID}", color="w", fontsize=7, ha="center", va="center",
                    bbox=dict(fc=colour(r.CLUSTER_ID), ec="none", alpha=.7, pad=1))
    s = cells[(cells.FRAME > f - tail) & (cells.FRAME <= f)]
    s = s[s.POSITION_X.between(cx - half, cx + half) & s.POSITION_Y.between(cy - half, cy + half)]
    alive = set(s[s.FRAME == f].CELL_TRACK_ID)
    for tid, g in s[s.CELL_TRACK_ID.isin(alive)].sort_values("FRAME").groupby("CELL_TRACK_ID"):
        c = plt.cm.hsv((tid * 0.618) % 1)
        ax.plot(g.POSITION_X, g.POSITION_Y, "-", color=c, lw=.9); ax.plot(g.POSITION_X.iloc[-1], g.POSITION_Y.iloc[-1], ".", color=c, ms=4)
    j = ev[(ev.EVENT == "JOIN") & (ev.FRAME > f - ev_window) & (ev.FRAME <= f)]
    pos = cells.set_index("ID").loc[j.CELL_SPOT_ID, ["POSITION_X", "POSITION_Y"]]
    ax.plot(pos.POSITION_X, pos.POSITION_Y, "o", mfc="none", mec="w", ms=9, mew=1.5)
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy + half, cy - half); ax.set_xticks([]); ax.set_yticks([])
    nc = (cl.FRAME == f).sum(); nk = (cells.FRAME == f).sum()
    ax.set_title(f"movie frame {f}: {nc} cluster objects (contour + ID), {nk} cells (40-frame tails); "
                 f"white rings = JOIN in last {ev_window} frames; dotted contour = transient cluster (< 20 frames)", fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("movie"); ap.add_argument("--min-area", type=int, default=300)
    a = ap.parse_args()
    p = TwoLevelParams(cluster_min_area=a.min_area)
    out = run_dir(HERE, f"{a.movie}_A{a.min_area}"); logf = open(out / "log.txt", "w")
    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    mov = load_movie(a.movie); T = mov.shape[0]
    t0 = time.time(); res = run(mov, p, log=log); el = time.time() - t0
    save(res, out); np.savez_compressed(out / "labels.npz", labels=res["labels"])
    ev, cl, cells = res["events"], res["clusters"], res["cells"]
    summ = {"provenance": provenance(), "movie": a.movie, "params": p.to_dict(), "seconds": el,
            "n_cluster_objects": len(cl), "n_cluster_lineages": int(cl.CLUSTER_ID.nunique()),
            "cluster_lineage_len_median": float(cl.groupby("CLUSTER_ID").size().median()),
            "n_cell_spots": len(cells), "n_cell_tracks(>=2)": int((cells.groupby("CELL_TRACK_ID").size() >= 2).sum()),
            "events": ev.EVENT.value_counts().to_dict()}
    pj = ev[ev.EVENT.isin(["JOIN", "LEAVE"])]
    summ["join_leave_with_persistent_cluster_frac"] = float(pj.CLUSTER_PERSISTENT.astype(bool).mean()) if len(pj) else None
    summ["cluster_lineages_persistent"] = int(cl[cl.PERSISTENT].CLUSTER_ID.nunique())
    ends = ev[ev.EVENT.isin(["JOIN", "EXIT_FOV", "MOVIE_END", "LOST"])].EVENT.value_counts(normalize=True).round(3).to_dict()
    starts = ev[ev.EVENT.isin(["LEAVE", "ENTER_FOV", "MOVIE_START", "APPEAR"])].EVENT.value_counts(normalize=True).round(3).to_dict()
    summ.update(cell_track_end_fractions=ends, cell_track_start_fractions=starts)
    if a.movie == "timeconvol":  # cluster objects vs TrackMate spots (same detector, time-reversed numbering)
        ref = load_reference("trial_5", time="forward", n_frames=T).spots
        big = ref[ref.QUALITY >= a.min_area]
        hit = n = 0
        cg = {f: g for f, g in cl.groupby("FRAME")}
        for f, g in big.groupby("FRAME"):
            if f in cg:
                d, _ = cKDTree(cg[f][["POSITION_X", "POSITION_Y"]].to_numpy()).query(g[["POSITION_X", "POSITION_Y"]].to_numpy())
                hit += int((d < 1e-6).sum())
            n += len(g)
        summ["trackmate_spots_with_quality>=min_area"] = n
        summ["frac_of_those_identical_to_a_cluster_object"] = hit / n if n else np.nan
    dump_json(summ, out / "summary.json"); log(summ)
    # events vs time
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), dpi=110, sharex=True)
    b = (ev.FRAME // 50) * 50
    for k in ["JOIN", "LEAVE", "LOST", "APPEAR"]:
        c = ev[ev.EVENT == k].groupby(b[ev.EVENT == k]).size(); ax[0].plot(c.index, c.values, label=k)
    ax[0].set_ylabel("cell-track events / 50 frames"); ax[0].legend(fontsize=8)
    n_cl = cl.groupby("FRAME").size(); ax[1].plot(n_cl.index, n_cl.values, label="cluster objects")
    for k in ["CLUSTER_MERGE", "CLUSTER_SPLIT"]:
        c = ev[ev.EVENT == k].groupby(b[ev.EVENT == k]).size(); ax[1].plot(c.index, c.values, label=f"{k} / 50 frames")
    ax[1].set_xlabel("movie frame (forward)"); ax[1].legend(fontsize=8)
    fig.suptitle(f"{a.movie}: two-level tracker (cluster >= {a.min_area} px)"); fig.tight_layout(); fig.savefig(out / "events_vs_time.png"); plt.close(fig)
    for f, c in [(600, (256, 256)), (1000, (300, 250)), (1300, (300, 250)), (2000, (256, 256)), (3000, (256, 256))]:
        if f < T:  # some movies are shorter (31_2: 2964 frames)
            panel(mov, res, f, c, out / f"panel_mf{f}.png")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
