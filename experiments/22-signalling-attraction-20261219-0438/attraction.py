"""Experiment 22: does a signalling centre attract cells only while it signals? (mentor's question, 2026-12-09)

A. Clusters (exp 16 cluster lineages = the candidate signalling centres).
   Signal: mean raw fluorescence inside the cluster outline (exp 16 labels), minus the frame's 5th percentile
   (camera offset + dark background); per lineage R = s / running median (+-60 fr), x = -(R - 1), band-pass 4-12 min,
   Hilbert -> oscillation amplitude A_c(t). Noise level: the same with each lineage's series permuted in time
   (95th percentile, A95_cl). Oscillating = A_c >= A95_cl.
   Inflow: free cells (exp 20 velocity samples; cells outside clusters) whose distance to the cluster edge
   (centroid distance - equivalent radius) is 3-60 px (~11-220 um): u = speed x cos(velocity, toward centroid), um/min;
   per cluster-frame: mean u, mean cos (moving cells), n.
   (A1) continuous: inflow vs A_c / A95 within strata (500-frame windows x cluster-area terciles), stratum-weighted;
        CI by bootstrap over lineages.
   (A2) events: STOP = oscillating >= 80% of the 80 frames before t0 and <= 20% of the 60 frames after; START = the
        reverse. Inflow change (after - before, windows [t0-80, t0-10] and [t0+10, t0+80]) vs matched controls (other
        lineages alive over the same frames, oscillating >= 80% in both windows for STOP controls / quiet for START
        controls, area within x2): difference-in-differences, bootstrap over events.
B. Cells. Focal cells = exp 18 tracklets >= 200 frames (per-cell Hilbert amplitude A_i, as exp 21's per-cell check);
   neighbours = velocity samples 6-40 px away at the same frame; inflow toward the focal cell vs relative activity
   A_i / A_field(ring) (exp 21 leave-one-out ring amplitude), within strata of time window and field amplitude;
   control: a pseudo-focal point 40 px from the cell in a random direction (same frame).
usage: attraction.py MOVIE"""
import glob, re, sys, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import ndimage as ndi, signal
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
EXP = HERE.parent; E21 = EXP / "21-phase-qc-20261219-0336"
sys.path.insert(0, str(E21)); sys.path.insert(0, str(EXP))
import qc_lib as Q
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
SOS = signal.butter(3, [1 / 48, 1 / 16], btype="band", fs=1.0, output="sos")
D_IN, D_OUT, PRE, POST, MINLEN = 3, 60, 80, 60, 160


def lineage_amp(t, s, rng):
    """t: frames (sorted, may have gaps), s: signal. Returns frames (contiguous after bridging <= 10-frame gaps),
    amplitude, and the null amplitudes (time-permuted)."""
    full = np.arange(t[0], t[-1] + 1); ss = np.interp(full, t, s); ok = np.isin(full, t)
    gaps = ndi.label(~ok)[0]; big = np.zeros_like(ok)
    for k in range(1, gaps.max() + 1):
        if (gaps == k).sum() > 10: big |= gaps == k
    F0 = ndi.median_filter(ss, size=121, mode="nearest"); x = -(ss / np.where(np.abs(F0) > 1e-9, F0, np.nan) - 1); x = np.nan_to_num(x)
    if len(x) < 3 * 18: return None
    A = np.abs(signal.hilbert(signal.sosfiltfilt(SOS, x)))
    An = np.abs(signal.hilbert(signal.sosfiltfilt(SOS, rng.permutation(x))))
    A[big] = np.nan; A[:20] = np.nan; A[-20:] = np.nan; An[:20] = np.nan; An[-20:] = np.nan
    return full, A, An


def main():
    m = sys.argv[1]; out = run_dir(HERE, m); t0 = time.time(); rng = np.random.default_rng(22)
    R16 = Q.latest(Q.E16 / f"runs/*-{m}_dic")
    cl = pd.read_parquet(R16 + "/clusters.parquet", columns=["FRAME", "CL", "CLUSTER_ID", "POSITION_X", "POSITION_Y", "N_PIXELS", "PERSISTENT"])
    labels = np.load(R16 + "/labels.npz")["labels"]; F = load_movie(m); T = labels.shape[0]
    # ---- A. cluster fluorescence per object
    sig = np.full(len(cl), np.nan); key = {(f, c): i for i, (f, c) in enumerate(zip(cl.FRAME, cl.CL))}
    for f, g in cl.groupby("FRAME"):
        a = np.asarray(F[f]).astype(np.float32); a -= np.percentile(a, 5); n = int(labels[f].max())
        if n == 0: continue
        mm = ndi.mean(a, labels[f], index=np.arange(1, n + 1))
        for c in g.CL: sig[key[(f, c)]] = mm[c - 1]
    del labels
    cl["S"] = sig; print(f"cluster signals {time.time() - t0:.0f}s", flush=True)
    amp_rows, null_all = [], []
    for cid, g in cl.sort_values("FRAME").groupby("CLUSTER_ID"):
        if len(g) < MINLEN: continue
        r = lineage_amp(g.FRAME.to_numpy(), g.S.to_numpy(), rng)
        if r is None: continue
        full, A, An = r; null_all.append(An[np.isfinite(An)])
        amp_rows.append(pd.DataFrame({"CLUSTER_ID": cid, "FRAME": full, "A": A}))
    amp = pd.concat(amp_rows, ignore_index=True); A95 = float(np.percentile(np.concatenate(null_all), 95))
    cl = cl.merge(amp, on=["CLUSTER_ID", "FRAME"], how="left"); cl["OSC"] = cl.A >= A95
    # ---- inflow per cluster-frame
    v = pd.read_parquet(Q.exp20_run(m) + "/velocity_samples.parquet", columns=["FRAME", "x", "y", "vx", "vy", "speed", "moving"])
    vg = {f: g for f, g in v.groupby("FRAME")}; infl = np.full((len(cl), 3), np.nan)
    cl = cl.reset_index(drop=True)
    for f, g in cl[cl.A.notna()].groupby("FRAME"):
        w = vg.get(f)
        if w is None: continue
        tr = cKDTree(w[["x", "y"]].to_numpy())
        for i, r in g.iterrows():
            req = np.sqrt(r.N_PIXELS / np.pi); idx = tr.query_ball_point([r.POSITION_X, r.POSITION_Y], req + D_OUT)
            if not idx: continue
            q = w.iloc[idx]; dx, dy = r.POSITION_X - q.x.to_numpy(), r.POSITION_Y - q.y.to_numpy(); dist = np.hypot(dx, dy); de = dist - req
            sel = (de >= D_IN) & (de <= D_OUT)
            if sel.sum() < 3: continue
            cosr = (q.vx.to_numpy() * dx + q.vy.to_numpy() * dy) / np.maximum(dist, 1e-9)
            mv = q.moving.to_numpy() & sel
            infl[i] = [np.mean(q.speed.to_numpy()[sel] * cosr[sel]), np.mean(cosr[mv]) if mv.any() else np.nan, sel.sum()]
    cl["INFLOW"], cl["COS_IN"], cl["N_NB"] = infl[:, 0], infl[:, 1], infl[:, 2]
    cl.to_parquet(out / "cluster_frames.parquet"); print(f"inflow done {time.time() - t0:.0f}s", flush=True)
    d = cl.dropna(subset=["A", "INFLOW"]).copy(); d["Arel"] = d.A / A95
    d["tw"] = d.FRAME // 500; d["sz"] = pd.qcut(d.N_PIXELS, 3, labels=False, duplicates="drop")
    d["abin"] = pd.cut(d.Arel, [0, 0.5, 1, 2, 4, np.inf], labels=False, include_lowest=True)
    def strat(dd, col="INFLOW"):
        g = dd.groupby(["tw", "sz", "abin"])[col].agg(["mean", "size"]).reset_index()
        w = g.groupby(["tw", "sz"])["size"].transform("sum"); g = g[g.groupby(["tw", "sz"]).abin.transform("nunique") >= 2]   # strata with >= 2 activity levels
        res = g.groupby("abin").apply(lambda x: np.average(x["mean"], weights=x["size"]) if len(x) else np.nan, include_groups=False)
        return res.reindex(range(5))
    cont = pd.DataFrame({"inflow_um_min": strat(d), "cos_in": strat(d.dropna(subset=["COS_IN"]), "COS_IN"), "n": d.groupby("abin").size().reindex(range(5))})
    ids = d.CLUSTER_ID.unique(); boots = []
    for b in range(200):
        pick = rng.choice(ids, len(ids)); dd = pd.concat([d[d.CLUSTER_ID == i] for i in pick]); boots.append(strat(dd).to_numpy())
    boots = np.array(boots); cont["ci_lo"], cont["ci_hi"] = np.nanpercentile(boots, 2.5, 0), np.nanpercentile(boots, 97.5, 0)
    cont.index = ["<0.5", "0.5-1", "1-2", "2-4", ">4"]; cont.index.name = "A / A95 (noise)"; cont.to_csv(out / "cluster_inflow_vs_activity.csv")
    # ---- events
    piv = cl.pivot_table(index="FRAME", columns="CLUSTER_ID", values="OSC", aggfunc="first").reindex(range(T)).astype(float)
    pin = cl.pivot_table(index="FRAME", columns="CLUSTER_ID", values="INFLOW", aggfunc="first").reindex(range(T))
    par = cl.pivot_table(index="FRAME", columns="CLUSTER_ID", values="N_PIXELS", aggfunc="first").reindex(range(T))
    ev = []
    for cid in piv.columns:
        o = piv[cid].to_numpy()
        for t in range(PRE, T - POST, 5):
            pre, post = o[t - PRE:t], o[t:t + POST]
            if np.isnan(pre).mean() > 0.2 or np.isnan(post).mean() > 0.2: continue
            fp, fq = np.nanmean(pre), np.nanmean(post)
            kind = "STOP" if (fp >= 0.8 and fq <= 0.2) else "START" if (fp <= 0.2 and fq >= 0.8) else None
            if kind and not any(e["CLUSTER_ID"] == cid and e["kind"] == kind and abs(e["t0"] - t) < PRE for e in ev):
                ev.append({"CLUSTER_ID": cid, "t0": t, "kind": kind})
    rows = []
    for e in ev:
        t = e["t0"]; cid = e["CLUSTER_ID"]; bw, aw = slice(t - PRE, t - 10), slice(t + 10, t + PRE)
        dfoc = np.nanmean(pin[cid].iloc[aw]) - np.nanmean(pin[cid].iloc[bw]); area0 = np.nanmean(par[cid].iloc[t - 10:t + 10])
        ctr = []
        for c2 in piv.columns:
            if c2 == cid: continue
            ob, oa = piv[c2].iloc[bw], piv[c2].iloc[aw]
            if ob.isna().mean() > 0.2 or oa.isna().mean() > 0.2: continue
            want = 1.0 if e["kind"] == "STOP" else 0.0
            if abs(ob.mean() - want) > 0.2 or abs(oa.mean() - want) > 0.2: continue
            a2 = np.nanmean(par[c2].iloc[t - 10:t + 10])
            if not (0.5 <= a2 / area0 <= 2): continue
            ctr.append(np.nanmean(pin[c2].iloc[aw]) - np.nanmean(pin[c2].iloc[bw]))
        rows.append({**e, "area": area0, "d_inflow_focal": dfoc, "n_controls": len(ctr), "d_inflow_controls": float(np.nanmean(ctr)) if ctr else np.nan})
    evd = pd.DataFrame(rows); evd["did"] = evd.d_inflow_focal - evd.d_inflow_controls; evd.to_csv(out / "events.csv", index=False)
    evsum = {}
    for kind in ["STOP", "START"]:
        x = evd[(evd.kind == kind)].did.dropna().to_numpy() if len(evd) else np.array([])
        bs = [np.mean(rng.choice(x, len(x))) for _ in range(2000)] if len(x) >= 3 else []
        evsum[kind] = {"events": int((evd.kind == kind).sum()) if len(evd) else 0, "with_controls": int(len(x)), "mean_did_um_min": float(np.mean(x)) if len(x) else None,
                       "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if len(bs) else None,
                       "mean_focal_change": float(evd[evd.kind == kind].d_inflow_focal.mean()) if len(evd) and (evd.kind == kind).any() else None}
    # ---- B. cells
    E = Q.latest(Q.E18 / f"runs/*-normalize-{m}-smooth5")
    s = pd.read_parquet(E + "/normalized.parquet", columns=["TL", "FRAME", "POSITION_X", "POSITION_Y", "R"]).sort_values(["TL", "FRAME"])
    zf = np.load(Q.latest(Q.E19 / f"runs/*-field-{m}") + "/field.npz")["z"]; v2 = np.load(Q.latest(E21 / f"runs/*-v2-{m}") + "/valid_v2.npz")
    zr, cr = Q.ring_field(zf, v2["valid_v2"]); Aring = np.abs(zr) / np.maximum(cr, 1)
    foc = []
    for tl, g in s.groupby("TL"):
        if len(g) < 200 or g.FRAME.diff().max() != 1: continue
        x = -(g.R.to_numpy() - 1); Ai = np.abs(signal.hilbert(signal.sosfiltfilt(SOS, x - x.mean())))
        k = np.arange(30, len(g) - 30, 5)
        foc.append(pd.DataFrame({"TL": tl, "FRAME": g.FRAME.to_numpy()[k], "x": g.POSITION_X.to_numpy()[k], "y": g.POSITION_Y.to_numpy()[k], "Ai": Ai[k]}))
    foc = pd.concat(foc, ignore_index=True)
    bi = np.clip((foc.y // 8).astype(int), 0, 63); bj = np.clip((foc.x // 8).astype(int), 0, 63)
    foc["Afield"] = Aring[foc.FRAME, bi, bj]; foc["ringok"] = v2["ring_ok"][foc.FRAME, bi, bj]; foc = foc[foc.ringok & (foc.Afield > 0)]
    ang = rng.uniform(0, 2 * np.pi, len(foc)); foc["px"], foc["py"] = foc.x + 40 * np.cos(ang), foc.y + 40 * np.sin(ang)
    res_c = np.full((len(foc), 2), np.nan)
    for f, g in foc.groupby("FRAME"):
        w = vg.get(f)
        if w is None or len(w) < 5: continue
        tr = cKDTree(w[["x", "y"]].to_numpy()); W_ = w[["x", "y", "vx", "vy", "speed"]].to_numpy()
        for col, (cx, cy) in enumerate([("x", "y"), ("px", "py")]):
            pts = g[[cx, cy]].to_numpy(); lists = tr.query_ball_point(pts, 40)
            for j, (p, idx) in enumerate(zip(pts, lists)):
                if not idx: continue
                q = W_[idx]; dx, dy = p[0] - q[:, 0], p[1] - q[:, 1]; dist = np.hypot(dx, dy); sel = dist >= 6
                if sel.sum() < 2: continue
                res_c[foc.index.get_indexer([g.index[j]])[0], col] = np.mean(q[sel, 4] * (q[sel, 2] * dx[sel] + q[sel, 3] * dy[sel]) / dist[sel])
    foc["in_focal"], foc["in_pseudo"] = res_c[:, 0], res_c[:, 1]; foc = foc.dropna(subset=["in_focal", "in_pseudo"])
    foc["rel"] = foc.Ai / foc.Afield; foc["relq"] = pd.qcut(foc.rel, 5, labels=False, duplicates="drop"); foc["tw"] = foc.FRAME // 500
    foc["fq"] = pd.qcut(foc.Afield, 3, labels=False, duplicates="drop"); foc.to_parquet(out / "cell_focal.parquet")
    def strat_c(col):
        g = foc.groupby(["tw", "fq", "relq"])[col].agg(["mean", "size"]).reset_index()
        return g.groupby("relq").apply(lambda x: np.average(x["mean"], weights=x["size"]), include_groups=False)
    cellt = pd.DataFrame({"inflow_to_focal": strat_c("in_focal"), "inflow_to_pseudo": strat_c("in_pseudo"), "n": foc.groupby("relq").size(),
                          "rel_activity_median": foc.groupby("relq").rel.median()})
    cellt["excess"] = cellt.inflow_to_focal - cellt.inflow_to_pseudo
    tls = foc.TL.unique(); bt = []
    for b in range(200):
        pick = rng.choice(tls, len(tls)); ff = foc.set_index("TL").loc[pick].reset_index()
        g = ff.groupby(["tw", "fq", "relq"]).apply(lambda x: pd.Series({"e": (x.in_focal - x.in_pseudo).mean(), "n": len(x)}), include_groups=False).reset_index()
        bt.append(g.groupby("relq").apply(lambda x: np.average(x.e, weights=x.n), include_groups=False).reindex(cellt.index).to_numpy())
    bt = np.array(bt); cellt["excess_ci_lo"], cellt["excess_ci_hi"] = np.nanpercentile(bt, 2.5, 0), np.nanpercentile(bt, 97.5, 0)
    cellt.to_csv(out / "cell_inflow_vs_relative_activity.csv")
    # ---- figures
    fig, ax = plt.subplots(2, 3, figsize=(18, 10), dpi=95)
    top = cl.dropna(subset=["A"]).groupby("CLUSTER_ID").size().sort_values().index[-3:]
    for k, cid in enumerate(top):
        g = cl[cl.CLUSTER_ID == cid].sort_values("FRAME"); a = ax[0, k]
        a.plot(g.FRAME, g.S / g.S.rolling(121, center=True, min_periods=20).median(), lw=.6, color="grey", label="cluster fluorescence / baseline")
        a2 = a.twinx(); a2.plot(g.FRAME, g.A / A95, color="C0", lw=1.2, label="oscillation amplitude / noise"); a2.axhline(1, color="C0", ls=":", lw=.8)
        a2.plot(g.FRAME, g.INFLOW.rolling(15, center=True, min_periods=3).mean() * 2, color="C3", lw=1, label="inflow (um/min) x2")
        a.set_title(f"{m} cluster lineage {cid} ({len(g)} frames)", fontsize=9); a.set_xlabel("frame"); a2.legend(fontsize=7, loc="upper right"); a.legend(fontsize=7, loc="upper left")
    x_ = np.arange(5); ax[1, 0].errorbar(x_, cont.inflow_um_min, yerr=[cont.inflow_um_min - cont.ci_lo, cont.ci_hi - cont.inflow_um_min], fmt="o-", capsize=3)
    ax[1, 0].set_xticks(x_); ax[1, 0].set_xticklabels(cont.index); ax[1, 0].set_xlabel("cluster oscillation amplitude / noise level"); ax[1, 0].set_ylabel("inflow of nearby cells (um/min)")
    ax[1, 0].axhline(0, color="k", lw=.6); ax[1, 0].set_title("clusters: inflow vs signalling (stratified by time and size; CI over lineages)", fontsize=9)
    if len(evd):
        for k, kind in enumerate(["STOP", "START"]):
            x = evd[evd.kind == kind]
            ax[1, 1].scatter(np.full(len(x), k) + rng.uniform(-.1, .1, len(x)), x.did, s=20, label=f"{kind} (n={len(x)})")
        ax[1, 1].axhline(0, color="k", lw=.6); ax[1, 1].set_xticks([0, 1]); ax[1, 1].set_xticklabels(["stops signalling", "starts signalling"])
        ax[1, 1].set_ylabel("change in inflow vs matched controls (um/min)"); ax[1, 1].set_title("cluster events: difference-in-differences", fontsize=9)
    xx = np.arange(len(cellt)); ax[1, 2].errorbar(xx, cellt.excess, yerr=[cellt.excess - cellt.excess_ci_lo, cellt.excess_ci_hi - cellt.excess], fmt="o-", capsize=3, label="toward cell minus toward pseudo-point")
    ax[1, 2].set_xticks(xx); ax[1, 2].set_xticklabels([f"{r:.2f}" for r in cellt.rel_activity_median]); ax[1, 2].axhline(0, color="k", lw=.6)
    ax[1, 2].set_xlabel("cell's oscillation / surrounding field (median of quintile)"); ax[1, 2].set_ylabel("excess inflow of neighbours (um/min)"); ax[1, 2].set_title("cells: attraction vs relative signalling", fontsize=9)
    fig.suptitle(f"{m}: does signalling attract? (exp 22)", fontsize=11); fig.tight_layout(); fig.savefig(out / "attraction.png"); plt.close(fig)
    res = {"provenance": provenance(), "movie": m, "seconds": time.time() - t0, "A95_cluster_noise": A95, "lineages_analysed": int(cl.dropna(subset=["A"]).CLUSTER_ID.nunique()),
           "cluster_frames": int(len(d)), "frac_cluster_frames_oscillating": float(d.Arel.ge(1).mean()), "continuous": cont.round(4).reset_index().to_dict("records"),
           "events": evsum, "cells": cellt.round(4).reset_index().to_dict("records"), "focal_samples": int(len(foc)), "focal_tracklets": int(foc.TL.nunique())}
    dump_json(res, out / "summary.json"); print({k: v_ for k, v_ in res.items() if k != "provenance"})


if __name__ == "__main__":
    main()
