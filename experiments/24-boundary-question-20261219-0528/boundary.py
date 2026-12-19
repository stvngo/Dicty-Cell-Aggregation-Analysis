"""Experiment 24: the boundary question (mentor): is the darkness of the wave what separates the clusters, or were
they already separated? Exp 20 could not answer it from occupancy because DIC detectability itself oscillates with
the cAMP phase. Here, measures that do not depend on detection counts.

A. Optical vs physical separation, per cluster over its own cAMP cycle (exp 22 cluster phase phi_c; 0 = cAMP peak):
   inside the DIC outline (exp 16 labels), the fraction of pixels bright in the raw fluorescence (> local background
   + 3 x pixel noise) and the number of separate bright fragments (>= 4 px); vs the DIC area itself (N_PIXELS /
   lineage running median). Oscillating clusters only; lineage-balanced, bootstrap over lineages; control: shifted phi.
B1. Neighbour separation rate (count-free strain): for pairs of velocity samples (exp 20; same frame) 6-30 px apart,
   d|r_j - r_i|/dt = (v_j - v_i) . e_ij (um/min); vs the leave-one-out ring phase at the pair midpoint (exp 21 V2),
   split by pair orientation relative to the propagation direction (|cos| > 0.7 along, < 0.3 across). Control: the
   same with every patch's phase series circularly shifted. Space-time block bootstrap.
B2. Gaps between neighbouring persistent clusters: minimum distance between exp 16 outlines (TrackMate contours),
   rate of change over 5 frames vs the ring phase at the gap midpoint; phases at gap-OPENING (gap goes from <= 2 px to
   >= 8 px within 10 frames) and CLOSING events vs uniform (Rayleigh test). Control: shifted phase.
usage: boundary.py MOVIE"""
import glob, sys, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent; EXP = HERE.parent; E21 = EXP / "21-phase-qc-20261219-0336"; E22 = EXP / "22-signalling-attraction-20261219-0438"
sys.path.insert(0, str(E21)); sys.path.insert(0, str(EXP))
import qc_lib as Q
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
NB = 12; EDG = np.linspace(-np.pi, np.pi, NB + 1); MIDD = np.degrees((EDG[:-1] + EDG[1:]) / 2); UMF = 3.731309 / 15 * 60
pbin = lambda p: np.clip(((p + np.pi) / (2 * np.pi) * NB).astype(int), 0, NB - 1)


def rayleigh(a):
    n = len(a)
    if n < 5: return np.nan, np.nan, n
    R = np.abs(np.mean(np.exp(1j * a))); Z = n * R * R; p = np.exp(-Z) * (1 + (2 * Z - Z * Z) / (4 * n) - (24 * Z - 132 * Z ** 2 + 76 * Z ** 3 - 9 * Z ** 4) / (288 * n * n))
    return float(R), float(min(max(p, 0), 1)), n


def lineage_curves(d, col, phcol, rng, nboot=500):
    g = d.assign(b=pbin(d[phcol].to_numpy())).groupby(["CLUSTER_ID", "b"])[col].mean().unstack()
    g = g[g.notna().sum(1) >= NB - 2]; g = g.sub(g.mean(1), axis=0)
    if len(g) < 3: return None
    mean = g.mean(0).reindex(range(NB)).to_numpy(); bs = np.array([g.iloc[rng.integers(0, len(g), len(g))].mean(0).reindex(range(NB)).to_numpy() for _ in range(nboot)])
    dep = np.nanmax(bs, 1) - np.nanmin(bs, 1)
    return mean, np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0), len(g), float(np.nanmax(mean) - np.nanmin(mean)), [float(np.percentile(dep, 2.5)), float(np.percentile(dep, 97.5))]


def main():
    m = sys.argv[1]; out = run_dir(HERE, m); t0 = time.time(); rng = np.random.default_rng(24)
    R16 = Q.latest(Q.E16 / f"runs/*-{m}_dic"); P2 = [r for r in sorted(glob.glob(str(E22 / f"runs/*-phaselocked-{m}"))) if "crashed" not in r][-1]
    cp = pd.read_parquet(P2 + "/cluster_phase_frames.parquet")   # exp 22 part 2: per cluster-frame phase phi, shifted phi_ctrl, osc flag
    labels = np.load(R16 + "/labels.npz")["labels"]; F = load_movie(m); T = labels.shape[0]
    # ---- A: bright fraction / fragments inside DIC outlines
    bf = np.full(len(cp), np.nan); frag = np.full(len(cp), np.nan); cp = cp.reset_index(drop=True)
    for f, g in cp.groupby("FRAME"):
        a = ndi.gaussian_filter(np.asarray(F[f]).astype(np.float32), 0.7)
        bg = ndi.zoom(ndi.percentile_filter(a[::4, ::4], 20, size=9), 4, order=1)[:512, :512]; sub = a - bg
        low = sub[sub < np.percentile(sub, 50)]; noise = 1.4826 * np.median(np.abs(low - np.median(low)))
        bright = sub > 3 * noise; L = labels[f]
        for i, c in zip(g.index, g.CL):
            mk = L == c
            if mk.sum() == 0: continue
            bf[i] = bright[mk].mean(); lab, n = ndi.label(bright & mk); sz = np.bincount(lab.ravel())[1:] if n else np.array([]); frag[i] = int((sz >= 4).sum())
    del labels
    cp["bright_frac"], cp["fragments"] = bf, frag
    cp = cp.sort_values(["CLUSTER_ID", "FRAME"]); cp["area_rel"] = cp.N_PIXELS / cp.groupby("CLUSTER_ID").N_PIXELS.transform(lambda s: s.rolling(121, center=True, min_periods=20).median())
    cp.to_parquet(out / "cluster_optical.parquet"); print(f"A done {time.time() - t0:.0f}s", flush=True)
    osc = cp[cp.osc]; A_res = {}
    for col in ["bright_frac", "fragments", "area_rel"]:
        for phcol in ["phi", "phi_ctrl"]:
            r = lineage_curves(osc.dropna(subset=[col]), col, phcol, rng)
            if r: A_res[(col, phcol)] = r
    # ---- field phase (ring, V2) and shifted control
    z = np.load(Q.latest(Q.E19 / f"runs/*-field-{m}") + "/field.npz")["z"]; V = np.load(Q.latest(E21 / f"runs/*-v2-{m}") + "/valid_v2.npz"); v2 = V["valid_v2"]
    zr, cr = Q.ring_field(z, v2); okr = v2 & (cr >= 8); ux, uy, *_ = Q.directions(z, v2, 7)
    lags = rng.integers(200, T - 200, z.shape[1:]); zs = Q.circ_shift(z, lags); v2s = Q.circ_shift(v2, lags); zrs, crs = Q.ring_field(zs, v2s); oks = v2s & (crs >= 8); del z, zs
    phr, phs = np.angle(zr), np.angle(zrs); del zr, zrs
    # ---- B1: neighbour separation rate
    v = pd.read_parquet(Q.exp20_run(m) + "/velocity_samples.parquet", columns=["FRAME", "x", "y", "vx", "vy", "speed"])
    acc = {k: np.zeros((2, NB, 2)) for k in ["along", "across", "all"]}   # [real/ctrl][bin][sum, n]
    units = {}
    for f, g in v.groupby("FRAME"):
        if f % 2 or len(g) < 10: continue
        P = g[["x", "y"]].to_numpy(); V_ = g[["vx", "vy"]].to_numpy() * g[["speed"]].to_numpy()
        pr = cKDTree(P).query_pairs(30, output_type="ndarray")
        if len(pr) == 0: continue
        e = P[pr[:, 1]] - P[pr[:, 0]]; dd = np.hypot(e[:, 0], e[:, 1]); keep = dd >= 6; pr, e, dd = pr[keep], e[keep], dd[keep]; e /= dd[:, None]
        rate = ((V_[pr[:, 1]] - V_[pr[:, 0]]) * e).sum(1)
        mx, my = (P[pr[:, 0], 0] + P[pr[:, 1], 0]) / 2, (P[pr[:, 0], 1] + P[pr[:, 1], 1]) / 2
        bi = np.clip((my // 8).astype(int), 0, 63); bj = np.clip((mx // 8).astype(int), 0, 63)
        nX, nY = ux[f, bi, bj], uy[f, bi, bj]; ca = np.abs(e[:, 0] * nX + e[:, 1] * nY)
        for k_, (ph_, ok_) in enumerate([(phr, okr), (phs, oks)]):
            sel = ok_[f, bi, bj] & np.isfinite(ca); b = pbin(ph_[f, bi, bj])
            for cls, cm in [("along", ca > 0.7), ("across", ca < 0.3), ("all", np.ones_like(ca, bool))]:
                s2 = sel & cm
                np.add.at(acc[cls][k_, :, 0], b[s2], rate[s2]); np.add.at(acc[cls][k_, :, 1], b[s2], 1)
                if k_ == 0 and cls == "all":
                    u = (f // 200) * 100 + (bi[s2] // 16) * 4 + (bj[s2] // 16)
                    for uu in np.unique(u):
                        mu = u == uu; arr = units.setdefault(uu, np.zeros((NB, 2))); np.add.at(arr[:, 0], b[s2][mu], rate[s2][mu]); np.add.at(arr[:, 1], b[s2][mu], 1)
    UA = np.array(list(units.values())); bs = np.array([(lambda k: UA[k, :, 0].sum(0) / np.maximum(UA[k, :, 1].sum(0), 1))(rng.integers(0, len(UA), len(UA))) for _ in range(500)])
    B1 = {cls: {"real": acc[cls][0, :, 0] / np.maximum(acc[cls][0, :, 1], 1), "ctrl": acc[cls][1, :, 0] / np.maximum(acc[cls][1, :, 1], 1), "n": acc[cls][0, :, 1]} for cls in acc}
    B1["all"]["lo"], B1["all"]["hi"] = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    print(f"B1 done {time.time() - t0:.0f}s", flush=True)
    # ---- B2: gaps between neighbouring persistent clusters
    cl = pd.read_parquet(R16 + "/clusters.parquet", columns=["FRAME", "CLUSTER_ID", "POSITION_X", "POSITION_Y", "N_PIXELS", "PERSISTENT", "POLY_X", "POLY_Y"]); cl = cl[cl.PERSISTENT]
    gaps = []
    for f, g in cl.groupby("FRAME"):
        if len(g) < 2: continue
        rows = g.to_dict("records")
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if len(a["POLY_X"]) < 3 or len(b["POLY_X"]) < 3: continue
                if np.hypot(a["POSITION_X"] - b["POSITION_X"], a["POSITION_Y"] - b["POSITION_Y"]) > np.sqrt(a["N_PIXELS"] / np.pi) + np.sqrt(b["N_PIXELS"] / np.pi) + 80: continue
                pa = np.c_[a["POLY_X"], a["POLY_Y"]]; pb = np.c_[b["POLY_X"], b["POLY_Y"]]; dmin, k = cKDTree(pb).query(pa); ii = int(np.argmin(dmin))
                mxy = (pa[ii] + pb[k[ii]]) / 2
                gaps.append((f, min(a["CLUSTER_ID"], b["CLUSTER_ID"]), max(a["CLUSTER_ID"], b["CLUSTER_ID"]), float(dmin[ii]), mxy[0], mxy[1]))
    gp = pd.DataFrame(gaps, columns=["FRAME", "c1", "c2", "gap", "mx", "my"]).sort_values(["c1", "c2", "FRAME"])
    gp["gap_s"] = gp.groupby(["c1", "c2"]).gap.transform(lambda s: s.rolling(3, center=True, min_periods=1).median())
    nxt = gp.assign(FRAME=gp.FRAME - 5)[["c1", "c2", "FRAME", "gap_s"]].rename(columns={"gap_s": "gap_next"})
    gp = gp.merge(nxt, on=["c1", "c2", "FRAME"], how="left"); gp["rate_um_min"] = (gp.gap_next - gp.gap_s) / 5 * UMF
    bi = np.clip((gp.my // 8).astype(int), 0, 63).to_numpy(); bj = np.clip((gp.mx // 8).astype(int), 0, 63).to_numpy(); ff = gp.FRAME.to_numpy()
    gp["phase"] = np.where(okr[ff, bi, bj], phr[ff, bi, bj], np.nan); gp["phase_ctrl"] = np.where(oks[ff, bi, bj], phs[ff, bi, bj], np.nan)
    gp.to_parquet(out / "cluster_gaps.parquet")
    B2 = {}
    for phcol in ["phase", "phase_ctrl"]:
        q = gp.dropna(subset=[phcol, "rate_um_min"]); b = pbin(q[phcol].to_numpy())
        B2[phcol] = (q.groupby(b).rate_um_min.mean().reindex(range(NB)).to_numpy(), q.groupby(b).size().reindex(range(NB)).to_numpy())
    ev_open, ev_close = [], []
    for (c1, c2), g in gp.groupby(["c1", "c2"]):
        gs = g.set_index("FRAME").gap_s
        for f in gs.index:
            w = gs.loc[f:f + 10]
            if len(w) < 5: continue
            if gs.loc[f] <= 2 and w.iloc[-1] >= 8: ev_open.append(g[g.FRAME == f].iloc[0])
            if gs.loc[f] >= 8 and w.iloc[-1] <= 2: ev_close.append(g[g.FRAME == f].iloc[0])
    evo = pd.DataFrame(ev_open).drop_duplicates(["c1", "c2"]) if ev_open else pd.DataFrame(columns=gp.columns)
    evc = pd.DataFrame(ev_close).drop_duplicates(["c1", "c2"]) if ev_close else pd.DataFrame(columns=gp.columns)
    ray = {"open": rayleigh(evo.phase.dropna().to_numpy()), "close": rayleigh(evc.phase.dropna().to_numpy()),
           "open_ctrl": rayleigh(evo.phase_ctrl.dropna().to_numpy()), "close_ctrl": rayleigh(evc.phase_ctrl.dropna().to_numpy())}
    print(f"B2 done {time.time() - t0:.0f}s", flush=True)
    # ---- figures
    fig, ax = plt.subplots(2, 3, figsize=(18, 9.5), dpi=95)
    for k, (col, lab_) in enumerate([("bright_frac", "fraction of DIC-cluster pixels bright in fluorescence"), ("fragments", "bright fragments inside the DIC outline"), ("area_rel", "DIC cluster area / running median")]):
        for phcol, sty in [("phi", "o-"), ("phi_ctrl", "s--")]:
            r = A_res.get((col, phcol))
            if r is None: continue
            mean, lo, hi, n, dep, dci = r; ax[0, k].plot(MIDD, mean, sty, ms=3, label=f"{'cluster phase' if phcol == 'phi' else 'shifted control'} ({n} lineages; depth {dep:.3f})")
            if phcol == "phi": ax[0, k].fill_between(MIDD, lo, hi, alpha=.2)
        ax[0, k].axhline(0, color="k", lw=.6); ax[0, k].axvline(0, color="k", lw=.6); ax[0, k].set_xlabel("cluster's own phase (deg; 0 = cAMP peak)"); ax[0, k].set_ylabel(lab_ + "\n(relative to lineage mean)", fontsize=8); ax[0, k].legend(fontsize=7)
    ax[0, 0].set_title("A: does the cluster LOOK smaller / split in fluorescence at the cAMP peak?", fontsize=9); ax[0, 2].set_title("... while its physical (DIC) size changes?", fontsize=9)
    for cls, sty in [("along", "o-"), ("across", "^-")]:
        ax[1, 0].plot(MIDD, B1[cls]["real"], sty, ms=3, label=f"pairs along the wave"); ax[1, 0].plot(MIDD, B1[cls]["ctrl"], ":", color="grey")
    ax[1, 0].plot(MIDD, B1["all"]["real"], "k-", lw=2, label="all pairs"); ax[1, 0].fill_between(MIDD, B1["all"]["lo"], B1["all"]["hi"], color="k", alpha=.15)
    ax[1, 0].axhline(0, color="k", lw=.6); ax[1, 0].set_xlabel("wave phase at the pair (deg)"); ax[1, 0].set_ylabel("separation rate of neighbours (um/min; + = moving apart)"); ax[1, 0].legend(["along the wave", "(control)", "across the wave", "(control)", "all pairs"], fontsize=7)
    ax[1, 0].set_title("B1: do neighbouring cells move apart when the wave passes?", fontsize=9)
    for phcol, sty in [("phase", "o-"), ("phase_ctrl", "s--")]:
        mean, n = B2[phcol]; ax[1, 1].plot(MIDD, mean, sty, ms=3, label=f"{'wave phase at the gap' if phcol == 'phase' else 'shifted control'} (n = {int(np.nansum(n))})")
    ax[1, 1].axhline(0, color="k", lw=.6); ax[1, 1].set_xlabel("wave phase at the gap (deg)"); ax[1, 1].set_ylabel("rate of change of cluster gap (um/min)"); ax[1, 1].legend(fontsize=7); ax[1, 1].set_title("B2: do gaps between clusters widen when the wave passes?", fontsize=9)
    for k_, (lab2, e) in enumerate([("gap opens", evo), ("gap closes", evc)]):
        ph_ = e.phase.dropna().to_numpy() if len(e) else np.array([])
        ax[1, 2].hist(np.degrees(ph_), bins=np.linspace(-180, 180, 13), alpha=.5, label=f"{lab2}: n={len(ph_)}, Rayleigh p={ray['open' if k_ == 0 else 'close'][1]:.2g}")
    ax[1, 2].set_xlabel("wave phase at the event (deg)"); ax[1, 2].legend(fontsize=7); ax[1, 2].set_title("B2: phase at gap-opening / closing events", fontsize=9)
    fig.suptitle(f"{m}: does the wave separate clusters? (exp 24)", fontsize=11); fig.tight_layout(); fig.savefig(out / "boundary.png"); plt.close(fig)
    res = {"provenance": provenance(), "movie": m, "seconds": time.time() - t0,
           "A": {f"{c}|{p}": {"depth": r[4], "depth_ci": r[5], "lineages": r[3], "min_phase_deg": float(MIDD[np.nanargmin(r[0])]), "max_phase_deg": float(MIDD[np.nanargmax(r[0])])} for (c, p), r in A_res.items()},
           "B1": {cls: {"real": np.round(B1[cls]["real"], 4).tolist(), "ctrl": np.round(B1[cls]["ctrl"], 4).tolist(), "n_pairs": int(B1[cls]["n"].sum()),
                        "depth_real": float(np.nanmax(B1[cls]["real"]) - np.nanmin(B1[cls]["real"])), "depth_ctrl": float(np.nanmax(B1[cls]["ctrl"]) - np.nanmin(B1[cls]["ctrl"]))} for cls in B1},
           "B1_all_ci": [np.round(B1["all"]["lo"], 4).tolist(), np.round(B1["all"]["hi"], 4).tolist()],
           "B2": {k: {"rate_by_phase": np.round(v[0], 4).tolist(), "n": int(np.nansum(v[1]))} for k, v in B2.items()}, "B2_events_rayleigh": ray,
           "cluster_pairs": int(gp[["c1", "c2"]].drop_duplicates().shape[0])}
    dump_json(res, out / "summary.json"); print({k: res[k] for k in ["A", "B2_events_rayleigh", "cluster_pairs"]}); print({c: (round(res["B1"][c]["depth_real"], 4), round(res["B1"][c]["depth_ctrl"], 4), res["B1"][c]["n_pairs"]) for c in res["B1"]})


if __name__ == "__main__":
    main()
