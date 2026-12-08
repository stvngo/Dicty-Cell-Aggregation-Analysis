"""Tracklet tables and track-tail images for an exp 16 run (also called by run_real.py).

A first version of run_real.py defined a 'track' as a connected component of the whole link graph. Merge/split links
(17-26 k per movie) join many cells into giant components, so per-track statistics (stationary flags) were meaningless
and the tail images drew lines jumping across the field. Tracklets here are chains of one-in/one-out links (as exp 14's
`chains`), i.e. broken at every merge and split. usage: tracklets.py RUN_DIR MOVIE_DIC"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from dic_track import load_exclude
from dictytrack.io import load_movie
from dictytrack.run import dump_json


def tracklets(cells: pd.DataFrame, ce: pd.DataFrame) -> pd.DataFrame:
    indeg = ce.SPOT_TARGET_ID.value_counts(); outdeg = ce.SPOT_SOURCE_ID.value_counts()
    keep = (outdeg.reindex(ce.SPOT_SOURCE_ID).to_numpy() == 1) & (indeg.reindex(ce.SPOT_TARGET_ID).to_numpy() == 1)
    idx = pd.Index(cells.ID); e = ce[keep]; a, b = idx.get_indexer(e.SPOT_SOURCE_ID), idx.get_indexer(e.SPOT_TARGET_ID)
    ok = (a >= 0) & (b >= 0); n = len(idx)
    _, lab = connected_components(coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(n, n)), directed=False)
    return cells.assign(TL=lab)


def table(s: pd.DataFrame) -> pd.DataFrame:
    g = s.sort_values(["TL", "FRAME"]).groupby("TL")
    t = pd.DataFrame({"f0": g.FRAME.min(), "f1": g.FRAME.max(), "n": g.size(), "xa": g.POSITION_X.first(), "ya": g.POSITION_Y.first(),
                      "xb": g.POSITION_X.last(), "yb": g.POSITION_Y.last(), "sx": g.POSITION_X.std(), "sy": g.POSITION_Y.std()})
    t["dur"] = t.f1 - t.f0 + 1; t["net"] = np.hypot(t.xb - t.xa, t.yb - t.ya); t["spread"] = np.hypot(t.sx.fillna(0), t.sy.fillna(0))
    t["stationary"] = (t.dur >= 200) & (t.net < 3) & (t.spread < 1.5)     # exp 12's criterion
    return t.drop(columns=["sx", "sy"])


def tails(s, movie, out, labels=None, frames=None, h=90):
    mv = load_movie(movie); T = mv.shape[0]; ex = load_exclude(movie)
    for f in frames or [T // 6, T // 2, 5 * T // 6]:
        cx = cy = 256; img = np.asarray(mv[f]).astype(float); c = img[cy - h:cy + h, cx - h:cx + h]
        fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=110)
        ax.imshow(img, cmap="gray", vmin=np.percentile(c, .5), vmax=np.percentile(c, 99.5))
        if labels is not None: ax.contour(labels[f] > 0, levels=[.5], colors="#ff2bd6", linewidths=1)
        ax.contour(ex, levels=[.5], colors="y", linewidths=.8)
        w = s[(s.FRAME > f - 40) & (s.FRAME <= f) & s.POSITION_X.between(cx - h, cx + h) & s.POSITION_Y.between(cy - h, cy + h)]
        alive = set(w[w.FRAME == f].TL)
        for tl, g in w[w.TL.isin(alive)].sort_values("FRAME").groupby("TL"):
            col = plt.cm.hsv((tl * 0.618) % 1); ax.plot(g.POSITION_X, g.POSITION_Y, "-", color=col, lw=1); ax.plot(g.POSITION_X.iloc[-1], g.POSITION_Y.iloc[-1], ".", color=col, ms=4)
        ax.set_xlim(cx - h, cx + h); ax.set_ylim(cy + h, cy - h); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{movie} frame {f}: tracklets (40-frame tails), clusters magenta, masks yellow", fontsize=8)
        fig.tight_layout(); fig.savefig(Path(out) / f"tails_f{f}.png"); plt.close(fig)


def main():
    R = Path(sys.argv[1]); movie = sys.argv[2]
    cells = pd.read_parquet(R / "cells.parquet"); ce = pd.read_parquet(R / "cell_edges.parquet")
    s = tracklets(cells, ce); t = table(s); t.to_parquet(R / "tracklets.parquet")
    old = R / "tracks.parquet"
    if old.exists(): old.rename(R / "tracks_components_superseded.parquet")
    labels = np.load(R / "labels.npz")["labels"]
    tails(s, movie, R, labels)
    res = {"tracklets": len(t), "tracklet_len_median": float(t.dur.median()), "tracklets_ge_100": int((t.dur >= 100).sum()),
           "spots_on_tracklets_ge_100": float(t[t.dur >= 100].n.sum() / t.n.sum()), "stationary_tracklets": int(t.stationary.sum()),
           "stationary_spot_frac": float(t[t.stationary].n.sum() / t.n.sum())}
    dump_json(res, R / "tracklets_summary.json"); print(movie, res)


if __name__ == "__main__":
    main()
