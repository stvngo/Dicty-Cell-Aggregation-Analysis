"""Exp 24 supplements: (1) CIs for the cluster-gap rate vs wave phase (B2) by bootstrap over cluster pairs, each pair's
curve taken relative to its own mean (removes the steady approach of aggregating clusters); (2) visual check of part A:
the same oscillating cluster at its cAMP peak (phi_c ~ 0) and trough (phi_c ~ +-180), DIC vs raw fluorescence, DIC
outline overlaid. usage: boundary_extra.py MOVIE"""
import glob, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent; EXP = HERE.parent
sys.path.insert(0, str(EXP / "21-phase-qc-20261219-0336")); sys.path.insert(0, str(EXP))
import qc_lib as Q
from dictytrack.io import load_movie
from dictytrack.run import dump_json
NB = 12; MIDD = np.degrees(np.linspace(-np.pi, np.pi, NB + 1)[:-1] + np.pi / NB)
pbin = lambda p: np.clip(((p + np.pi) / (2 * np.pi) * NB).astype(int), 0, NB - 1)
m = sys.argv[1]; R = Q.latest(HERE / f"runs/*-{m}"); rng = np.random.default_rng(241)
gp = pd.read_parquet(R + "/cluster_gaps.parquet"); out = {}
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), dpi=100)
for phcol, sty in [("phase", "o-"), ("phase_ctrl", "s--")]:
    q = gp.dropna(subset=[phcol, "rate_um_min"]); g = q.assign(b=pbin(q[phcol].to_numpy())).groupby(["c1", "c2", "b"]).rate_um_min.mean().unstack()
    g = g[g.notna().sum(1) >= 6]; g = g.sub(g.mean(1), axis=0); mean = g.mean(0).reindex(range(NB)).to_numpy()
    bs = np.array([g.iloc[rng.integers(0, len(g), len(g))].mean(0).reindex(range(NB)).to_numpy() for _ in range(1000)]); lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
    dep = np.nanmax(bs, 1) - np.nanmin(bs, 1)
    out[phcol] = {"pairs": int(len(g)), "mean": np.round(mean, 3).tolist(), "lo": np.round(lo, 3).tolist(), "hi": np.round(hi, 3).tolist(),
                  "depth": float(np.nanmax(mean) - np.nanmin(mean)), "depth_ci": [float(np.percentile(dep, 2.5)), float(np.percentile(dep, 97.5))]}
    ax[0].plot(MIDD, mean, sty, ms=3, label=f"{'wave phase' if phcol == 'phase' else 'shifted control'} ({len(g)} cluster pairs)"); ax[0].fill_between(MIDD, lo, hi, alpha=.2)
ax[0].axhline(0, color="k", lw=.6); ax[0].set_xlabel("wave phase at the gap (deg)"); ax[0].set_ylabel("gap rate, relative to the pair's mean (um/min)"); ax[0].legend(fontsize=7)
ax[0].set_title(f"{m}: cluster gaps vs wave phase (95% CI over cluster pairs)", fontsize=9)
# visual check of part A
co = pd.read_parquet(R + "/cluster_optical.parquet"); osc = co[co.osc]
best = osc.groupby("CLUSTER_ID").size().idxmax(); g = osc[osc.CLUSTER_ID == best].sort_values("FRAME")
pk = g.iloc[(np.abs(g.phi)).argsort()[:1]].iloc[0]; near = g[(g.FRAME - pk.FRAME).abs() < 40]
tr = near.iloc[(np.abs(np.abs(near.phi) - np.pi)).argsort()[:1]].iloc[0]
R16 = Q.latest(Q.E16 / f"runs/*-{m}_dic"); cl = pd.read_parquet(R16 + "/clusters.parquet", columns=["FRAME", "CLUSTER_ID", "POLY_X", "POLY_Y", "POSITION_X", "POSITION_Y", "N_PIXELS"])
Fl, D = load_movie(m), load_movie(m + "_dic")
fig2, ax2 = plt.subplots(2, 2, figsize=(9, 9), dpi=100)
for c, (row, ttl) in enumerate([(pk, "cluster cAMP peak"), (tr, "cluster cAMP trough")]):
    f = int(row.FRAME); poly = cl[(cl.FRAME == f) & (cl.CLUSTER_ID == best)].iloc[0]; h = int(np.sqrt(poly.N_PIXELS / np.pi) + 25); cx, cy = int(poly.POSITION_X), int(poly.POSITION_Y)
    sl = (slice(max(cy - h, 0), cy + h), slice(max(cx - h, 0), cx + h)); ext = (sl[1].start - .5, sl[1].stop - .5, sl[0].stop - .5, sl[0].start - .5)
    d = np.asarray(D[f]).astype(float)[sl]; fl = ndi.gaussian_filter(np.asarray(Fl[f]).astype(float), 0.7)[sl]
    ax2[0, c].imshow(d, cmap="gray", vmin=np.percentile(d, 1), vmax=np.percentile(d, 99.5), extent=ext); ax2[1, c].imshow(fl, cmap="gray", vmin=np.percentile(fl, 1), vmax=np.percentile(fl, 99.7), extent=ext)
    for a in ax2[:, c]:
        a.plot(np.r_[poly.POLY_X, poly.POLY_X[0]], np.r_[poly.POLY_Y, poly.POLY_Y[0]], "-", color="#ff2bd6", lw=1); a.set_xticks([]); a.set_yticks([])
    ax2[0, c].set_title(f"DIC, frame {f} ({ttl}, phi = {np.degrees(row.phi):.0f} deg)", fontsize=8)
    ax2[1, c].set_title(f"fluorescence: bright fraction {row.bright_frac:.2f}, fragments {int(row.fragments)}", fontsize=8)
fig2.suptitle(f"{m}: cluster lineage {best}, magenta = DIC outline", fontsize=9); fig2.tight_layout(); fig2.savefig(R + "/example_cluster_peak_vs_trough.png"); plt.close(fig2)
# bright fraction over time for that lineage
ax[1].plot(g.FRAME, g.bright_frac, lw=.7, label="bright fraction (fluorescence)"); a1 = ax[1].twinx(); a1.plot(g.FRAME, g.area_rel, color="C1", lw=.7); a1.set_ylabel("DIC area / running median", color="C1")
ax[1].set_xlabel("frame"); ax[1].set_title(f"cluster {best}: fluorescence vs DIC size", fontsize=9); ax[1].legend(fontsize=7)
ax[2].scatter(np.degrees(g.phi), g.bright_frac, s=3, alpha=.4); ax[2].set_xlabel("cluster phase (deg)"); ax[2].set_ylabel("bright fraction"); ax[2].set_title("same cluster: bright fraction vs its phase", fontsize=9)
fig.tight_layout(); fig.savefig(R + "/boundary_extra.png"); plt.close(fig)
co_ = co[co.osc]; out["bright_frac_mean_osc"] = float(co_.bright_frac.mean()); out["fragments_mean_osc"] = float(co_.fragments.mean())
dump_json(out, Path(R) / "boundary_extra.json"); print(m, {k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("pairs", "depth", "depth_ci")}) for k, v in out.items()})
