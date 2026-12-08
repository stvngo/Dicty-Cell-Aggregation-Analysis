"""Brightfield (DIC) tracking of a movie and comparison with the fluorescence trackers.

usage: run_real.py MOVIE   (5_1_timeconvol | 5_2_timeconvol | 31_2_timeconvol; brightfield = <movie>_dic)
Writes runs/<ts>-<movie>/: spots/edges (DIC tracks, forward time), summary.json, agreement.csv, speeds.csv, tails_mf*.png.
Fluorescence comparison tracks: exp 11 combined rule (A_rel, k_snr 1.5 / k_contrast 1 / floor 40) and the replica (exp 06).
"""
import glob, sys, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from brightfield_detect import BFParams, detect_movie
from dictytrack.akt import AKTParams, track
from dictytrack.intrinsic import describe
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir

P = BFParams(radii=(2.0, 2.5, 3.0, 3.5, 4.0), k_snr=2.5, k_dark=1.5, t_avg=1)
AKT = AKTParams(allow_gap_closing=True, gap_max_distance=5.0, merge_max_distance=3.0, split_max_distance=3.0)
UM, SEC = 3.731309, 15.0


def chains(sp, ed):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    indeg = ed.SPOT_TARGET_ID.value_counts(); outdeg = ed.SPOT_SOURCE_ID.value_counts()
    keep = (outdeg.reindex(ed.SPOT_SOURCE_ID).to_numpy() == 1) & (indeg.reindex(ed.SPOT_TARGET_ID).to_numpy() == 1)
    idx = pd.Index(sp.ID); e = ed[keep]
    a, b = idx.get_indexer(e.SPOT_SOURCE_ID), idx.get_indexer(e.SPOT_TARGET_ID); ok = (a >= 0) & (b >= 0); n = len(idx)
    _, lab = connected_components(coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(n, n)), directed=False)
    return sp.assign(TL=lab)


def speeds(sp, ed, dt=5):
    s = chains(sp, ed).sort_values(["TL", "FRAME"])
    key = pd.Series(np.arange(len(s)), index=pd.MultiIndex.from_arrays([s.TL.to_numpy(), s.FRAME.to_numpy()]))
    j = key.reindex(pd.MultiIndex.from_arrays([s.TL.to_numpy(), s.FRAME.to_numpy() + dt])).to_numpy()
    ok = ~np.isnan(j); i = np.nonzero(ok)[0]; j = j[ok].astype(int)
    x, y, f = s.POSITION_X.to_numpy(), s.POSITION_Y.to_numpy(), s.FRAME.to_numpy()
    v = np.hypot(x[j] - x[i], y[j] - y[i]) / dt * UM / SEC * 60  # um/min
    return pd.DataFrame({"FRAME": f[i], "speed_um_min": v})


def smoothed_positions(sp, ed, half=25):
    """DIC track positions averaged over +-half frames along their tracklet (to compare with the 51-frame fluorescence)."""
    s = chains(sp, ed).sort_values(["TL", "FRAME"])
    g = s.groupby("TL")
    sx = g.POSITION_X.transform(lambda v: v.rolling(2 * half + 1, center=True, min_periods=1).mean())
    sy = g.POSITION_Y.transform(lambda v: v.rolling(2 * half + 1, center=True, min_periods=1).mean())
    return s.assign(SX=sx, SY=sy)


def agreement(dic, fl, frames, r=4.0, xcol="POSITION_X", ycol="POSITION_Y"):
    rows = []
    for f in frames:
        a = dic[dic.FRAME == f]; b = fl[fl.FRAME == f]
        if len(a) == 0 or len(b) == 0: continue
        da, _ = cKDTree(b[["POSITION_X", "POSITION_Y"]].to_numpy()).query(a[[xcol, ycol]].to_numpy())
        db, _ = cKDTree(a[[xcol, ycol]].to_numpy()).query(b[["POSITION_X", "POSITION_Y"]].to_numpy())
        rows.append({"FRAME": f, "n_dic": len(a), "n_fl": len(b), "dic_with_fl": float(np.mean(da <= r)), "fl_with_dic": float(np.mean(db <= r))})
    return pd.DataFrame(rows)


def main():
    movie = sys.argv[1]; bf = movie.replace("_timeconvol", "_dic")
    out = run_dir(HERE, movie); logf = open(out / "log.txt", "w")
    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    t0 = time.time()
    sp = detect_movie(bf, P); log(f"detected {len(sp)} spots in {time.time() - t0:.0f}s")
    ed = track(sp[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], AKT, log=lambda *a: None)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]
    sp.to_parquet(out / "spots.parquet"); ed.to_parquet(out / "edges.parquet"); log(f"linked {len(ed)} in {time.time() - t0:.0f}s")
    T = load_movie(movie).shape[0]; frames = list(range(25, T, 50))
    # fluorescence comparison sets
    E11 = HERE.parent / "11-background-relative-detection-20261207-0018/runs"
    rel = sorted(glob.glob(str(E11 / f"*-real-{movie}-snr1.5_c1_floor40")))[-1]
    fl = {"fluor combined rule (exp 11)": (pd.read_parquet(rel + "/A_rel/spots.parquet"), pd.read_parquet(rel + "/A_rel/edges.parquet"))}
    rep = sorted(glob.glob(str(HERE.parent / f"06-*/runs/*-{movie}_thr99")))[-1]
    rs = pd.read_parquet(rep + "/spots.parquet"); re_ = pd.read_parquet(rep + "/edges.parquet")
    rs = rs.assign(FRAME=T - 1 - rs.FRAME); linked = set(re_.SPOT_SOURCE_ID) | set(re_.SPOT_TARGET_ID)
    fl["fluor replica (threshold 99)"] = (rs[rs.ID.isin(linked)], re_.rename(columns={"SPOT_SOURCE_ID": "SPOT_TARGET_ID", "SPOT_TARGET_ID": "SPOT_SOURCE_ID"}))
    sm = smoothed_positions(sp, ed)
    ag = []
    for name, (fs, fe) in fl.items():
        for mode, d, xc, yc in [("instantaneous", sp, "POSITION_X", "POSITION_Y"), ("DIC averaged +-25 frames", sm, "SX", "SY")]:
            a = agreement(d, fs, frames, xcol=xc, ycol=yc).assign(reference=name, mode=mode); ag.append(a)
    ag = pd.concat(ag); ag.to_csv(out / "agreement.csv", index=False)
    win = [(0, T // 3), (T // 3, 2 * T // 3), (2 * T // 3, T)]
    agw = []
    for (lo, hi) in win:
        w = ag[(ag.FRAME >= lo) & (ag.FRAME < hi)].groupby(["reference", "mode"])[["n_dic", "n_fl", "dic_with_fl", "fl_with_dic"]].mean().round(3)
        agw.append(w.assign(frames=f"{lo}-{hi}"))
    agw = pd.concat(agw).reset_index()
    # speeds
    sv = []
    for name, (s_, e_) in [("DIC (this exp)", (sp, ed))] + list(fl.items()):
        v = speeds(s_, e_)
        for lo, hi in win:
            x = v[(v.FRAME >= lo) & (v.FRAME < hi)].speed_um_min
            sv.append({"tracks": name, "frames": f"{lo}-{hi}", "median_speed_um_min": float(x.median()), "p90_speed_um_min": float(x.quantile(0.9)), "n": len(x)})
    sv = pd.DataFrame(sv); sv.to_csv(out / "speeds.csv", index=False)
    # tails screenshots on the DIC image
    B = load_movie(bf); s2 = chains(sp, ed)
    for f in [T // 4, T // 2, 3 * T // 4]:
        h = 80; cx = cy = 256
        img = np.asarray(B[f]).astype(float); lo_, hi_ = np.percentile(img, [1, 99])
        fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
        ax.imshow(img, cmap="gray", vmin=lo_, vmax=hi_)
        w = s2[(s2.FRAME > f - 40) & (s2.FRAME <= f) & s2.POSITION_X.between(cx - h, cx + h) & s2.POSITION_Y.between(cy - h, cy + h)]
        alive = set(w[w.FRAME == f].TL)
        for tl, g in w[w.TL.isin(alive)].sort_values("FRAME").groupby("TL"):
            c = plt.cm.hsv((tl * 0.618) % 1); ax.plot(g.POSITION_X, g.POSITION_Y, "-", color=c, lw=1); ax.plot(g.POSITION_X.iloc[-1], g.POSITION_Y.iloc[-1], ".", color=c, ms=4)
        ax.set_xlim(cx - h, cx + h); ax.set_ylim(cy + h, cy - h); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{bf} frame {f}: DIC tracks, 40-frame tails", fontsize=9); fig.tight_layout(); fig.savefig(out / f"tails_mf{f}.png"); plt.close(fig)
    res = {"provenance": provenance(), "movie": movie, "brightfield": bf, "params": P.to_dict(), "seconds": time.time() - t0,
           "intrinsic": describe(sp, ed), "agreement_by_window": agw.to_dict("records"), "speeds": sv.to_dict("records")}
    dump_json(res, out / "summary.json")
    log(agw.to_string()); log(sv.round(3).to_string())


if __name__ == "__main__":
    main()
