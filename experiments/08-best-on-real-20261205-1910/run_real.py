"""Apply a candidate tracker to the REAL timeconvol movie (forward time) and compare with TrackMate trial_5.

usage: run_real.py --detector log_r3_q3 --linker aktgap [--movie timeconvol] [--no-ref]
Outputs (run dir): spots.parquet / edges.parquet (forward time), summary.json, tails_mf*.png (track tails,
TrackMate | ours), cosine_vs_time.png (+csv): mean cos(v, wave) with velocities over dt=5 frames.
"""
import argparse, sys, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "07-candidates-on-synthetic-20261205-1840"))
from run_candidates import DETECTORS, LINKERS
from dictytrack import detectors as D
from dictytrack.intrinsic import describe
from dictytrack.io import load_movie, load_reference
from dictytrack.run import dump_json, provenance, run_dir

EXP = Path(__file__).resolve().parent
WAVE = np.array([-0.875, -0.485]); WAVE /= np.linalg.norm(WAVE)   # math coords (y up), points down-left


def chains(spots, edges):
    """tracklet label per spot: maximal linear chains (in = out = 1 interior)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    indeg = edges.SPOT_TARGET_ID.value_counts(); outdeg = edges.SPOT_SOURCE_ID.value_counts()
    keep = (outdeg.reindex(edges.SPOT_SOURCE_ID).to_numpy() == 1) & (indeg.reindex(edges.SPOT_TARGET_ID).to_numpy() == 1)
    idx = pd.Index(spots.ID); e = edges[keep]
    a, b = idx.get_indexer(e.SPOT_SOURCE_ID), idx.get_indexer(e.SPOT_TARGET_ID); ok = (a >= 0) & (b >= 0)
    n = len(idx)
    _, lab = connected_components(coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(n, n)), directed=False)
    return spots.assign(TL=lab)


def cosines(spots, edges, dt=5):
    s = chains(spots, edges).sort_values(["TL", "FRAME"])
    g = s.groupby("TL")
    x, y, f, tl = s.POSITION_X.to_numpy(), s.POSITION_Y.to_numpy(), s.FRAME.to_numpy(), s.TL.to_numpy()
    # partner dt frames later in the same tracklet (frames may skip within a chain via coasting edges)
    key = pd.Series(np.arange(len(s)), index=pd.MultiIndex.from_arrays([tl, f]))
    j = key.reindex(pd.MultiIndex.from_arrays([tl, f + dt])).to_numpy()
    ok = ~np.isnan(j); i = np.nonzero(ok)[0]; j = j[ok].astype(int)
    dx, dy = x[j] - x[i], -(y[j] - y[i])            # math coords (y up)
    sp = np.hypot(dx, dy); m = sp > 1e-9
    c = (dx[m] * WAVE[0] + dy[m] * WAVE[1]) / sp[m]
    return pd.DataFrame({"FRAME": f[i][m], "cos": c, "speed": sp[m] / dt})


def tails(mov, frame, tr_list, names, center, half=64, L=40, path=None):
    fig, axs = plt.subplots(1, len(tr_list), figsize=(4.2 * len(tr_list), 4.4), dpi=110)
    cx, cy = center
    for ax, (sp, ed), nm in zip(np.atleast_1d(axs), tr_list, names):
        ax.imshow(np.asarray(mov[frame]), cmap="gray", vmin=0, vmax=255)
        s = chains(sp[(sp.FRAME > frame - L) & (sp.FRAME <= frame)], ed)
        s = s[s.POSITION_X.between(cx - half, cx + half) & s.POSITION_Y.between(cy - half, cy + half)]
        rng = np.random.default_rng(0); cols = {}
        for tl, g in s.sort_values("FRAME").groupby("TL"):
            if (g.FRAME == frame).any():
                c = cols.setdefault(tl, plt.cm.hsv(rng.random()))
                ax.plot(g.POSITION_X, g.POSITION_Y, "-", color=c, lw=1)
                ax.plot(g.POSITION_X.iloc[-1], g.POSITION_Y.iloc[-1], "o", ms=3, color=c)
        n_now = int((sp.FRAME == frame).sum())
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy + half, cy - half); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{nm}: {n_now} spots in frame; tails = last {L} frames", fontsize=8)
    fig.suptitle(f"movie frame {frame} (forward time)", fontsize=9); fig.tight_layout()
    fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--detector", default="log_r3_q3"); ap.add_argument("--linker", default="aktgap")
    ap.add_argument("--movie", default="timeconvol"); ap.add_argument("--no-ref", action="store_true")
    a = ap.parse_args()
    out = run_dir(EXP, f"{a.movie}_{a.detector}+{a.linker}")
    mov = load_movie(a.movie); T = mov.shape[0]
    t0 = time.time()
    fn, kw = DETECTORS[a.detector]
    sp = D.run_movie(fn, mov, ((f, f) for f in range(T)), n_jobs=16, **kw)
    sp["AREA"] = sp.AREA.astype(float).fillna(np.pi * 9); sp["RADIUS"] = np.sqrt(sp.AREA / np.pi)
    t1 = time.time()
    ed = LINKERS[a.linker](sp[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]])
    t2 = time.time()
    sp.to_parquet(out / "spots.parquet"); ed.to_parquet(out / "edges.parquet")
    res = {"provenance": provenance(), "detector": a.detector, "linker": a.linker, "movie": a.movie,
           "seconds_detect": t1 - t0, "seconds_link": t2 - t1, "ours": describe(sp, ed)}
    trs, names = [(sp, ed)], [f"{a.detector}+{a.linker}"]
    if not a.no_ref and a.movie == "timeconvol":
        ref = load_reference("trial_5", time="forward", n_frames=T)
        res["trackmate"] = describe(ref.spots, ref.edges)
        trs, names = [(ref.spots, ref.edges)] + trs, ["TrackMate trial_5"] + names
    for f, c in [(300, (256, 256)), (900, (300, 250)), (1300, (300, 250)), (1800, (250, 300))]:
        tails(mov, f, trs, names, c, path=out / f"tails_mf{f}.png")
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=110)
    rows = []
    for (s, e), nm in zip(trs, names):
        c = cosines(s, e, 5); c["bin"] = c.FRAME // 50 * 50
        agg = c.groupby("bin").agg(mean_cos=("cos", "mean"), n=("cos", "size"), speed=("speed", "median")).reset_index()
        agg["tracker"] = nm; rows.append(agg)
        ax.plot(agg.bin, agg.mean_cos, label=f"{nm} (n={len(c):,})")
    pd.concat(rows).to_csv(out / "cosine_vs_time.csv", index=False)
    ax.axhline(0, color="k", lw=.5); ax.set_xlabel("movie frame (forward)"); ax.set_ylabel("mean cos(v, wave), dt=5")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "cosine_vs_time.png"); plt.close(fig)
    dump_json(res, out / "summary.json")
    print(res)


if __name__ == "__main__":
    main()
