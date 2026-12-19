"""Experiment 22, part 2: phase-locked attraction toward clusters (uses every cAMP cycle, not rare stop events).

Part 1 (attraction.py) found too few clean STOP / START events (0-2 with matched controls per movie) and an
inconsistent continuous relation; most long-lived clusters exist after the coherent-wave period. Here: each cluster
lineage's own phase phi_c(t) (Hilbert of its fluorescence, as part 1; 0 = darkest = cAMP peak). For neighbours of the
cluster at distance-to-edge bins 3-20, 20-40, 40-60 px: mean cos(velocity, toward cluster) (moving cells) per phi_c bin,
separately for frames where the cluster oscillates (A >= A95) and where it is quiet; lineage-balanced (each lineage's
curve, then the mean over lineages; bootstrap over lineages). Control: phi_c circularly shifted per lineage.
If a cluster's pulse attracts: inflow modulated by phi_c while oscillating (not while quiet, not in the control), with
the response delayed with distance. Source test: while oscillating, does the local wave propagate OUTWARD from the
cluster? (exp 21 V2 directions sampled at 8 points 30 px outside the edge; mean n . r_out).
usage: phase_locked.py MOVIE (needs part 1's cluster_frames.parquet)"""
import sys, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import ndimage as ndi, signal
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "21-phase-qc-20261219-0336")); sys.path.insert(0, str(HERE.parent))
import qc_lib as Q
from attraction import SOS
from dictytrack.run import dump_json, provenance, run_dir
DBINS = [(3, 20), (20, 40), (40, 60)]; NB = 12; EDG = np.linspace(-np.pi, np.pi, NB + 1); MIDD = np.degrees((EDG[:-1] + EDG[1:]) / 2)


def main():
    m = sys.argv[1]; out = run_dir(HERE, f"phaselocked-{m}"); t0 = time.time(); rng = np.random.default_rng(220)
    import glob, re
    P1 = sorted(r for r in glob.glob(str(HERE / "runs/*")) if re.fullmatch(rf"\d{{8}}-\d{{6}}-{m}", Path(r).name))[-1]   # part 1 run (exact name)
    cl = pd.read_parquet(P1 + "/cluster_frames.parquet"); A95 = float(pd.read_json(P1 + "/summary.json", typ="series")["A95_cluster_noise"])
    # cluster phase per lineage (same filtering as part 1) + shifted control
    rows = []
    for cid, g in cl.dropna(subset=["A"]).sort_values("FRAME").groupby("CLUSTER_ID"):
        t = g.FRAME.to_numpy(); full = np.arange(t[0], t[-1] + 1); ss = np.interp(full, t, g.S.to_numpy())
        F0 = ndi.median_filter(ss, size=121, mode="nearest"); x = np.nan_to_num(-(ss / F0 - 1))
        z = signal.hilbert(signal.sosfiltfilt(SOS, x)); lag = rng.integers(min(100, len(full) // 3), max(len(full) - min(100, len(full) // 3), min(100, len(full) // 3) + 1))
        rows.append(pd.DataFrame({"CLUSTER_ID": cid, "FRAME": full, "phi": np.angle(z), "phi_ctrl": np.roll(np.angle(z), lag)}))
    ph = pd.concat(rows, ignore_index=True); cl = cl.merge(ph, on=["CLUSTER_ID", "FRAME"], how="inner").dropna(subset=["A"])
    cl["osc"] = cl.A >= A95
    # neighbour cos by distance bin
    v = pd.read_parquet(Q.exp20_run(m) + "/velocity_samples.parquet", columns=["FRAME", "x", "y", "vx", "vy", "moving"]); v = v[v.moving]
    vg = {f: g[["x", "y", "vx", "vy"]].to_numpy() for f, g in v.groupby("FRAME")}
    cosd = np.full((len(cl), len(DBINS)), np.nan); cl = cl.reset_index(drop=True)
    for f, g in cl.groupby("FRAME"):
        w = vg.get(f)
        if w is None or len(w) < 3: continue
        tr = cKDTree(w[:, :2])
        for i, r in zip(g.index, g.itertuples()):
            req = np.sqrt(r.N_PIXELS / np.pi); idx = tr.query_ball_point([r.POSITION_X, r.POSITION_Y], req + 60)
            if not idx: continue
            q = w[idx]; dx, dy = r.POSITION_X - q[:, 0], r.POSITION_Y - q[:, 1]; dist = np.hypot(dx, dy); de = dist - req; c = (q[:, 2] * dx + q[:, 3] * dy) / np.maximum(dist, 1e-9)
            for k, (a, b) in enumerate(DBINS):
                s = (de >= a) & (de < b)
                if s.sum() >= 2: cosd[i, k] = c[s].mean()
    for k in range(len(DBINS)): cl[f"cos_d{k}"] = cosd[:, k]
    # source test: local wave direction (exp 21 V2, W 7) at 8 points 30 px outside the edge
    zf = np.load(Q.latest(Q.E19 / f"runs/*-field-{m}") + "/field.npz")["z"]; v2 = np.load(Q.latest(HERE.parent / f"21-phase-qc-20261219-0336/runs/*-v2-{m}") + "/valid_v2.npz")["valid_v2"]
    ux, uy, *_ = Q.directions(zf, v2, 7); del zf
    ang = np.linspace(0, 2 * np.pi, 8, endpoint=False); outw = np.full(len(cl), np.nan)
    req = np.sqrt(cl.N_PIXELS.to_numpy() / np.pi)
    for k, a in enumerate(ang):
        px = cl.POSITION_X.to_numpy() + (req + 30) * np.cos(a); py = cl.POSITION_Y.to_numpy() + (req + 30) * np.sin(a)
        bi = np.clip((py // 8).astype(int), 0, 63); bj = np.clip((px // 8).astype(int), 0, 63); f = cl.FRAME.to_numpy()
        val = ux[f, bi, bj] * np.cos(a) + uy[f, bi, bj] * np.sin(a)
        outw = np.where(np.isfinite(val), np.where(np.isfinite(outw), outw + val, val), outw)
        if k == 0: cnt = np.isfinite(val).astype(float)
        else: cnt += np.isfinite(val)
    cl["wave_outward"] = outw / np.maximum(cnt, 1); cl.loc[cnt < 3, "wave_outward"] = np.nan
    cl.to_parquet(out / "cluster_phase_frames.parquet")
    # lineage-balanced phase curves
    def curves(dd, phcol):
        res = {}
        b = np.clip(((dd[phcol] + np.pi) / (2 * np.pi) * NB).astype(int), 0, NB - 1)
        for k in range(len(DBINS)):
            g = dd.assign(bin=b).groupby(["CLUSTER_ID", "bin"])[f"cos_d{k}"].mean().unstack()
            g = g[g.notna().sum(1) >= NB - 2]; g = g.sub(g.mean(1), axis=0)   # each lineage's curve relative to its own mean (removes steady drift)
            res[k] = g
        return res
    out_tab = []; figdat = {}
    for state in ["oscillating", "quiet"]:
        dd = cl[cl.osc] if state == "oscillating" else cl[~cl.osc]
        for phcol in ["phi", "phi_ctrl"]:
            cv = curves(dd, phcol)
            for k, g in cv.items():
                if len(g) < 3: continue
                mean = g.mean(0).reindex(range(NB)).to_numpy(); bs = np.array([g.iloc[rng.integers(0, len(g), len(g))].mean(0).reindex(range(NB)).to_numpy() for _ in range(500)])
                lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
                depth = float(np.nanmax(mean) - np.nanmin(mean)); dbs = np.nanmax(bs, 1) - np.nanmin(bs, 1)
                peak = float(MIDD[np.nanargmax(mean)])
                out_tab.append({"state": state, "phase": "cluster phase" if phcol == "phi" else "shifted control", "distance_px": f"{DBINS[k][0]}-{DBINS[k][1]}", "lineages": len(g),
                                "modulation_depth": round(depth, 4), "depth_ci": [round(float(np.percentile(dbs, 2.5)), 4), round(float(np.percentile(dbs, 97.5)), 4)], "peak_phase_deg": peak})
                figdat[(state, phcol, k)] = (mean, lo, hi, len(g))
    tab = pd.DataFrame(out_tab); tab.to_csv(out / "phase_locked_inflow.csv", index=False); print(tab.to_string(index=False))
    src = cl.groupby("osc").wave_outward.agg(["mean", "count"]); print("wave outward from cluster (mean n . r_out):", src.to_dict())
    lin = cl[cl.osc].groupby("CLUSTER_ID").wave_outward.mean().dropna(); bsrc = [lin.sample(len(lin), replace=True, random_state=i).mean() for i in range(1000)] if len(lin) > 2 else []
    # figure
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), dpi=100)
    for k in range(len(DBINS)):
        for state, ls in [("oscillating", "-"), ("quiet", ":")]:
            key = (state, "phi", k)
            if key in figdat:
                mean, lo, hi, n = figdat[key]; ax[k].plot(MIDD, mean, "o" + ls, ms=3, label=f"{state} (cluster phase, {n} lineages)")
                if state == "oscillating": ax[k].fill_between(MIDD, lo, hi, alpha=.2)
        key = ("oscillating", "phi_ctrl", k)
        if key in figdat: ax[k].plot(MIDD, figdat[key][0], "s--", ms=3, color="grey", label="oscillating, shifted control")
        ax[k].axhline(0, color="k", lw=.6); ax[k].axvline(0, color="k", lw=.6); ax[k].set_xlabel("cluster's own phase (deg; 0 = cluster cAMP peak)")
        ax[k].set_title(f"neighbours {DBINS[k][0]}-{DBINS[k][1]} px from the cluster edge", fontsize=9); ax[k].legend(fontsize=7)
    ax[0].set_ylabel("cos(velocity, toward cluster), relative to lineage mean")
    fig.suptitle(f"{m}: is inflow toward a cluster locked to the cluster's own cAMP cycle? (exp 22)", fontsize=10); fig.tight_layout(); fig.savefig(out / "phase_locked.png"); plt.close(fig)
    res = {"provenance": provenance(), "movie": m, "seconds": time.time() - t0, "table": out_tab,
           "wave_outward_when_oscillating": float(src.loc[True, "mean"]) if True in src.index else None, "wave_outward_when_quiet": float(src.loc[False, "mean"]) if False in src.index else None,
           "wave_outward_osc_lineage_ci": [float(np.percentile(bsrc, 2.5)), float(np.percentile(bsrc, 97.5))] if len(bsrc) else None, "lineages_osc": int(len(lin))}
    dump_json(res, out / "summary.json")


if __name__ == "__main__":
    main()
