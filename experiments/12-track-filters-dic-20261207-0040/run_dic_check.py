"""DIC / brightfield support of tracks, and evaluation of track filters against it, on real movies.

usage: run_dic_check.py MOVIE TRACKER_NAME SPOTS EDGES [--reversed] [--step 50]
  MOVIE: timeconvol (brightfield = c1) | 5_1_timeconvol | 5_2_timeconvol | 31_2_timeconvol (brightfield = *_dic)
Writes runs/<ts>-<movie>-<tracker>/: spot_scores.parquet (sampled frames), null_scores.parquet, tracks.parquet,
summary.json (support by category, filter evaluation), support_vs_time.png, examples_*.png.
A spot is "DIC-supported" when its darkness score exceeds the 95th percentile of random background points (>= 8 px
from any detected spot) of the SAME FRAME. (A first version pooled the null over all frames; the brightfield noise
estimate is inflated in crowded early frames, so early support collapsed to ~0 for every spot. Superseded.)
"""
import argparse, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from track_filters import DICParams, dic_score_frame, dic_scores, null_scores, track_table
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir

BF = {"timeconvol": "c1", "5_1_timeconvol": "5_1_dic", "5_2_timeconvol": "5_2_dic", "31_2_timeconvol": "31_2_dic"}


def read(p):
    p = Path(p); return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("movie"); ap.add_argument("tracker"); ap.add_argument("spots"); ap.add_argument("edges")
    ap.add_argument("--reversed", action="store_true"); ap.add_argument("--step", type=int, default=50)
    a = ap.parse_args()
    out = run_dir(HERE, f"{a.movie}-{a.tracker}"); p = DICParams()
    T = load_movie(a.movie).shape[0]
    sp = read(a.spots); ed = read(a.edges)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]
    if a.reversed:
        sp = sp.assign(FRAME=T - 1 - sp.FRAME)
    vcols = [c for c in ["QUALITY", "SNR", "CONTRAST"] if c in sp]
    tracks, member = track_table(sp, ed, vcols)
    frames = list(range(a.step // 2, T, a.step))
    linked = sp[sp.ID.isin(member.ID)]
    sc = dic_scores(linked, BF[a.movie], p, frames=frames)
    nl = null_scores(BF[a.movie], sp, p, frames)
    thr = nl.groupby("FRAME").DIC.quantile(0.95)          # per-frame null threshold
    d0 = float(thr.median())
    s = linked[linked.FRAME.isin(frames)].merge(member, on="ID").assign(DIC=lambda d: sc.reindex(d.ID).to_numpy())
    s["SUPPORTED"] = s.DIC > thr.reindex(s.FRAME).to_numpy()
    s.to_parquet(out / "spot_scores.parquet"); nl.to_parquet(out / "null_scores.parquet")
    sup = s.groupby("TRACK").SUPPORTED.agg(["mean", "size"]).rename(columns={"mean": "dic_support", "size": "n_sampled"})
    tracks = tracks.join(sup)
    tracks.to_parquet(out / "tracks.parquet")
    # categories (spot-weighted, sampled frames)
    s = s.merge(tracks[["dur", "stationary"] + [f"mean_{c}" for c in vcols]], left_on="TRACK", right_index=True)
    cat = np.select([s.dur < 5, s.dur < 20, s.stationary, s.dur >= 200], ["flicker (<5 frames)", "short (5-19)", "long, stationary", "long (>=200), moving"], "medium (20-199)")
    s["CAT"] = cat
    by_cat = s.groupby("CAT").agg(spots=("ID", "size"), dic_supported=("SUPPORTED", "mean")).round(3)
    # filter evaluation: removed vs kept spots (sampled frames)
    qcol = "mean_SNR" if "mean_SNR" in s else "mean_QUALITY"
    qs = np.nanpercentile(tracks[qcol], [10, 25])
    filters = {"min duration 5": s.dur >= 5, "min duration 10": s.dur >= 10, "min duration 20": s.dur >= 20,
               f"{qcol} >= p10 ({qs[0]:.2f})": s[qcol] >= qs[0], f"{qcol} >= p25 ({qs[1]:.2f})": s[qcol] >= qs[1],
               "not stationary": ~s.stationary,
               f"duration 10 + {qcol} p10 + not stationary": (s.dur >= 10) & (s[qcol] >= qs[0]) & ~s.stationary}
    fe = []
    for k, keep in filters.items():
        fe.append({"filter": k, "spots_removed": float(1 - keep.mean()), "removed_dic_supported": float(s[~keep].SUPPORTED.mean()) if (~keep).any() else np.nan,
                   "kept_dic_supported": float(s[keep].SUPPORTED.mean()), "tracks_removed": float(1 - tracks.index.isin(s[keep].TRACK).mean())})
    fe = pd.DataFrame(fe)
    # support vs time
    tv = s.groupby("FRAME").SUPPORTED.mean()
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=110)
    ax.plot(tv.index, tv.values, label="all linked spots")
    for c in ["long (>=200), moving", "long, stationary", "flicker (<5 frames)"]:
        x = s[s.CAT == c].groupby("FRAME").SUPPORTED.mean()
        if len(x): ax.plot(x.index, x.values, label=c, lw=1)
    ax.axhline(0.05, color="k", lw=.6, ls=":"); ax.text(5, 0.06, "null (random background) = 5% by construction", fontsize=7)
    ax.set_ylim(0, 1); ax.set_xlabel("movie frame"); ax.set_ylabel("fraction DIC-supported")
    ax.set_title(f"{a.movie} / {a.tracker}: tracked spots sitting on a dark brightfield object", fontsize=9); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "support_vs_time.png"); plt.close(fig)
    # example crops: stationary long tracks with lowest / highest support
    bfm = load_movie(BF[a.movie]); flm = load_movie(a.movie)
    st = tracks[tracks.stationary & (tracks.n_sampled >= 3)].sort_values("dic_support")
    for tag, sel in [("stationary_unsupported", st.head(4)), ("stationary_supported", st.tail(4))]:
        if len(sel) == 0: continue
        fig, axs = plt.subplots(2, len(sel), figsize=(2.6 * len(sel), 5.4), dpi=110, squeeze=False)
        for j, (tid, r) in enumerate(sel.iterrows()):
            f = int((r.f0 + r.f1) // 2); x, y = int(r.xa), int(r.ya); h = 20
            sl = (slice(max(y - h, 0), y + h), slice(max(x - h, 0), x + h))
            bf = np.asarray(bfm[f]).astype(float); lo, hi = np.percentile(bf, [1, 99])
            axs[0, j].imshow(np.asarray(flm[f])[sl], cmap="gray", vmin=0, vmax=255); axs[0, j].plot(h, h, "+", color="#ff2bd6")
            axs[1, j].imshow(bf[sl], cmap="gray", vmin=lo, vmax=hi); axs[1, j].plot(h, h, "+", color="#ff2bd6")
            axs[0, j].set_title(f"track {tid}: {int(r.dur)} fr, support {r.dic_support:.2f}", fontsize=7)
            for ax in axs[:, j]: ax.set_xticks([]); ax.set_yticks([])
        axs[0, 0].set_ylabel("fluorescence (conv.)", fontsize=7); axs[1, 0].set_ylabel("brightfield / DIC", fontsize=7)
        fig.tight_layout(); fig.savefig(out / f"examples_{tag}.png"); plt.close(fig)
    res = {"provenance": provenance(), "movie": a.movie, "brightfield": BF[a.movie], "tracker": a.tracker, "inputs": [a.spots, a.edges],
           "params": p.to_dict(), "sampled_frames_step": a.step, "null_p95_median_over_frames": d0, "spot_support_overall": float(s.SUPPORTED.mean()),
           "by_category": by_cat.reset_index().to_dict("records"), "filters": fe.round(4).to_dict("records"),
           "tracks": int(len(tracks)), "stationary_tracks": int(tracks.stationary.sum()),
           "stationary_tracks_support_median": float(tracks[tracks.stationary].dic_support.median()) if tracks.stationary.any() else None}
    dump_json(res, out / "summary.json")
    print(f"{a.movie} / {a.tracker}: overall support {res['spot_support_overall']:.3f}, per-frame null p95 median {d0:.2f}")
    print(by_cat.to_string()); print(fe.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
