"""Experiment 20: cell motion against the local cAMP-wave field (exp 19).

Inputs: exp 17's chosen tracks (DIC, coast5_cap; tracklets = one-in/one-out chains), exp 19's phase field
(phase phi per 8 px patch and frame; 0 = cAMP peak, (-pi, 0) = cAMP rising / wave front arriving, (0, pi) = falling /
wave back) and its noise-corrected propagation direction n (gradient averaged over 7 x 7 patches, speed_refine.py).
Velocity: 5-frame displacement along a tracklet (x(t+5) - x(t)), sampled at the patch and frame of the midpoint.
1. Chemotaxis vs phase. A = v_hat . (-n_hat): +1 = moving against the propagation, i.e. toward the wave source.
   NOTE the sign is opposite to the edge-features / Capture 4 convention (there cos = -1 meant toward the source).
   Per phase bin: mean A, P(A > 0.95) / isotropic 0.101, median speed, fraction moving. Control: the same with n taken
   150 frames (~37 min, > 5 periods) later at the same patch -- persistent drift survives that, wave-locked behaviour
   does not.
2. Density pull vs the wave. Local density = exp 19 patch occupancy smoothed over 3 patches (~90 um); g_hat = toward
   denser. Over time: mean v_hat . g_hat (cells move toward denser areas), mean (-n_hat) . g_hat (waves come from denser
   areas), mean A. By distance to the nearest persistent exp 16 cluster: v_hat . (toward that cluster) vs A.
3. The mentor's boundary question (does the dark wave separate the clusters, or were they already separated?):
   phase-locked average of local occupancy (detrended: minus its +-60-frame running median) and of its rate of change,
   per phase bin, on coherent patches; control: each patch's phase series circularly shifted by a random lag.
usage: motion_phase.py MOVIE"""
import glob, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
E16 = HERE.parent / "16-dic-tracking-20261208-0213"; E17 = HERE.parent / "17-dic-linking-fix-20261208-1428"; E19 = HERE.parent / "19-wave-phase-field-20261210-0458"
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(E16))
from tracklets import tracklets
from dictytrack.run import dump_json, provenance, run_dir
DT, B, W, CTRL_LAG, MOVE_PX = 5, 8, 7, 150, 0.5
UM_MIN = 3.731309 / (DT * 15) * 60
NB = 12; EDGES = np.linspace(-np.pi, np.pi, NB + 1); MID = (EDGES[:-1] + EDGES[1:]) / 2


def main():
    m = sys.argv[1]; out = run_dir(HERE, m)
    R19 = Path(sorted(glob.glob(str(E19 / f"runs/*-field-{m}")))[-1]); R17 = sorted(glob.glob(str(E17 / f"runs/*-{m}_dic-coast5_cap")))[-1]
    R16 = sorted(glob.glob(str(E16 / f"runs/*-{m}_dic")))[-1]
    d = np.load(R19 / "field.npz"); phi = np.angle(d["z"]).astype(np.float32); valid = d["valid"]; cov = d["cov"].astype(np.float32)
    sr = np.load(R19 / "speed_refined.npz"); ux, uy = sr[f"dir_x_W{W}"].astype(np.float32), sr[f"dir_y_W{W}"].astype(np.float32); wspd = sr[f"speed_W{W}"]
    T, nb, _ = phi.shape
    # --- velocities on tracklets
    cells = pd.read_parquet(R17 + "/cells.parquet", columns=["ID", "FRAME", "POSITION_X", "POSITION_Y"]); ce = pd.read_parquet(R17 + "/cell_edges.parquet")
    s = tracklets(cells, ce)[["TL", "FRAME", "POSITION_X", "POSITION_Y"]]
    a = s.merge(s.assign(FRAME=s.FRAME - DT), on=["TL", "FRAME"], suffixes=("", "_e"))
    dx, dy = (a.POSITION_X_e - a.POSITION_X).to_numpy(), (a.POSITION_Y_e - a.POSITION_Y).to_numpy()
    tm = (a.FRAME + DT // 2).to_numpy(); xm, ym = ((a.POSITION_X + a.POSITION_X_e) / 2).to_numpy(), ((a.POSITION_Y + a.POSITION_Y_e) / 2).to_numpy()
    bi = np.clip((ym // B).astype(int), 0, nb - 1); bj = np.clip((xm // B).astype(int), 0, nb - 1)
    disp = np.hypot(dx, dy); vx, vy = dx / np.maximum(disp, 1e-9), dy / np.maximum(disp, 1e-9)
    nX, nY = ux[tm, bi, bj], uy[tm, bi, bj]; ok = valid[tm, bi, bj] & np.isfinite(nX) & np.isfinite(nY) & (np.hypot(nX, nY) > 0.5)
    A = -(vx * nX + vy * nY) / np.maximum(np.hypot(nX, nY), 1e-9)
    tc = np.clip(tm + CTRL_LAG, 0, T - 1); cX, cY = ux[tc, bi, bj], uy[tc, bi, bj]; okc = ok & valid[tc, bi, bj] & np.isfinite(cX) & (np.hypot(cX, cY) > 0.5) & (tm + CTRL_LAG < T)
    Ac = -(vx * cX + vy * cY) / np.maximum(np.hypot(cX, cY), 1e-9)
    ph = phi[tm, bi, bj]; spd = disp * UM_MIN; moving = disp >= MOVE_PX
    v = pd.DataFrame({"FRAME": tm, "phase": ph, "A": A, "A_ctrl": Ac, "ok": ok, "ok_ctrl": okc, "speed": spd, "moving": moving, "bi": bi, "bj": bj, "vx": vx, "vy": vy, "x": xm, "y": ym,
                      "wave_speed": wspd[tm, bi, bj]})
    v.to_parquet(out / "velocity_samples.parquet")
    q = v[v.ok]; qm = q[q.moving]
    pb = pd.cut(qm.phase, EDGES, labels=False, include_lowest=True)
    ph_tab = pd.DataFrame({"phase_mid_deg": np.degrees(MID),
                           "mean_A": qm.groupby(pb).A.mean().reindex(range(NB)).to_numpy(),
                           "P_A_gt_0.95_over_iso": (qm.groupby(pb).A.apply(lambda x: (x > 0.95).mean()) / 0.1011).reindex(range(NB)).to_numpy(),
                           "n_moving": qm.groupby(pb).size().reindex(range(NB)).to_numpy(),
                           "median_speed_all": q.groupby(pd.cut(q.phase, EDGES, labels=False, include_lowest=True)).speed.median().reindex(range(NB)).to_numpy(),
                           "frac_moving": q.groupby(pd.cut(q.phase, EDGES, labels=False, include_lowest=True)).moving.mean().reindex(range(NB)).to_numpy()})
    qc = v[v.ok_ctrl & v.moving]; pbc = pd.cut(qc.phase, EDGES, labels=False, include_lowest=True)
    ph_tab["mean_A_ctrl_dir_150fr_later"] = qc.groupby(pbc).A_ctrl.mean().reindex(range(NB)).to_numpy()
    ph_tab.to_csv(out / "chemotaxis_vs_phase.csv", index=False)
    # time-resolved heat map (phase x 200-frame windows)
    tw = (qm.FRAME // 200).astype(int); hm = qm.groupby([tw, pb]).A.mean().unstack().reindex(columns=range(NB))
    # --- density pull
    dens = ndi.gaussian_filter(cov, (0, 3, 3)); gyd, gxd = np.gradient(dens, axis=(1, 2)); gk = np.hypot(gxd, gyd)
    GX, GY, GK = gxd[tm, bi, bj], gyd[tm, bi, bj], gk[tm, bi, bj]; okg = ok & (GK > 1e-3) & moving
    v_g = (vx * GX + vy * GY) / np.maximum(GK, 1e-9); w_g = -(nX * GX + nY * GY) / np.maximum(GK * np.hypot(nX, nY), 1e-9)
    dt_ = pd.DataFrame({"FRAME": tm[okg], "v_dot_g": v_g[okg], "wave_from_dense": w_g[okg], "A": A[okg]})
    dtab = dt_.groupby(dt_.FRAME // 200 * 200).mean().drop(columns="FRAME"); dtab.index.name = "frame_window"; dtab.to_csv(out / "density_vs_wave_vs_time.csv")
    # nearest persistent cluster
    cl = pd.read_parquet(R16 + "/clusters.parquet", columns=["FRAME", "POSITION_X", "POSITION_Y", "N_PIXELS", "PERSISTENT"]); cl = cl[cl.PERSISTENT]
    rows = []
    sel = np.nonzero(ok & moving)[0]; fr_sel = tm[sel]
    clg = {f: g for f, g in cl.groupby("FRAME")}
    for f in np.unique(fr_sel):
        g = clg.get(f)
        if g is None or len(g) == 0: continue
        idx = sel[fr_sel == f]; tr = cKDTree(g[["POSITION_X", "POSITION_Y"]].to_numpy()); dd, k = tr.query(np.c_[xm[idx], ym[idx]])
        cx, cy = g.POSITION_X.to_numpy()[k] - xm[idx], g.POSITION_Y.to_numpy()[k] - ym[idx]; cn = np.hypot(cx, cy)
        rows.append(pd.DataFrame({"dist_px": dd, "area_px": g.N_PIXELS.to_numpy()[k], "v_to_cluster": (vx[idx] * cx + vy[idx] * cy) / np.maximum(cn, 1e-9), "A": A[idx],
                                  "wave_from_cluster": -(nX[idx] * cx + nY[idx] * cy) / np.maximum(cn * np.hypot(nX[idx], nY[idx]), 1e-9)}))   # +1 = wave propagates away from the cluster
    cd = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["dist_px", "area_px", "v_to_cluster", "A", "wave_from_cluster"])
    db = pd.cut(cd.dist_px, [0, 20, 40, 80, 160, 1000]); ctab = cd.groupby(db, observed=True).agg(n=("A", "size"), v_to_cluster=("v_to_cluster", "mean"), A_toward_source=("A", "mean"),
                                                                                                 wave_from_cluster=("wave_from_cluster", "mean")); ctab.index = ctab.index.astype(str)
    ctab.to_csv(out / "cluster_pull_vs_distance.csv")
    # --- boundary question: phase-locked occupancy
    cdt = cov - ndi.median_filter(cov, size=(121, 1, 1), mode="nearest"); dcov = np.gradient(cov, axis=0)
    coh = valid.copy(); fl = np.nonzero(coh.reshape(T, -1).any(axis=0))[0]
    P = phi.reshape(T, -1); C = cdt.reshape(T, -1); D = dcov.reshape(T, -1); V = coh.reshape(T, -1)
    bins = np.clip(((P + np.pi) / (2 * np.pi) * NB).astype(int), 0, NB - 1)
    def locked(Pb, X, Vm):
        s_ = np.bincount(Pb[Vm], weights=X[Vm], minlength=NB); n_ = np.bincount(Pb[Vm], minlength=NB); return s_ / np.maximum(n_, 1)
    occ_l = locked(bins, C, V); docc_l = locked(bins, D, V)
    rng = np.random.default_rng(20); ctrl = []
    for r in range(20):
        sh = rng.integers(200, T - 200, P.shape[1]); Pc = np.take_along_axis(bins, (np.arange(T)[:, None] + sh[None]) % T, axis=0)
        ctrl.append(locked(Pc, D, V))
    ctrl = np.array(ctrl)
    btab = pd.DataFrame({"phase_mid_deg": np.degrees(MID), "occupancy_detrended": occ_l, "d_occupancy_dt": docc_l,
                         "ctrl_d_occ_mean": ctrl.mean(0), "ctrl_d_occ_sd": ctrl.std(0)}); btab.to_csv(out / "occupancy_vs_phase.csv", index=False)
    # --- figures
    fig, ax = plt.subplots(2, 3, figsize=(17, 9), dpi=100)
    x_ = np.degrees(MID)
    ax[0, 0].plot(x_, ph_tab.mean_A, "o-", label="wave direction at the same time"); ax[0, 0].plot(x_, ph_tab.mean_A_ctrl_dir_150fr_later, "s--", label="control: direction 150 frames later")
    ax[0, 0].axhline(0, color="k", lw=.6); ax[0, 0].axvspan(-180, 0, color="C2", alpha=.07); ax[0, 0].set_xlabel("wave phase (deg; 0 = cAMP peak, <0 rising, >0 falling)")
    ax[0, 0].set_ylabel("mean cos(velocity, toward source)"); ax[0, 0].legend(fontsize=7); ax[0, 0].set_title("chemotaxis index vs phase (moving cells)", fontsize=9)
    ax[0, 1].plot(x_, ph_tab.median_speed_all, "o-"); ax[0, 1].set_xlabel("wave phase (deg)"); ax[0, 1].set_ylabel("median cell speed (um/min)"); ax[0, 1].axvspan(-180, 0, color="C2", alpha=.07)
    a2 = ax[0, 1].twinx(); a2.plot(x_, ph_tab.P_A_gt_0_95_over_iso if "P_A_gt_0_95_over_iso" in ph_tab else ph_tab["P_A_gt_0.95_over_iso"], "C3s--"); a2.set_ylabel("P(heading within 18 deg of source) / random", color="C3")
    ax[0, 1].set_title("speed and directed fraction vs phase", fontsize=9)
    im = ax[0, 2].imshow(hm.to_numpy().T, aspect="auto", cmap="RdBu_r", vmin=-.3, vmax=.3, origin="lower", extent=(0, (hm.index.max() + 1) * 200, -180, 180))
    ax[0, 2].set_xlabel("frame"); ax[0, 2].set_ylabel("wave phase (deg)"); plt.colorbar(im, ax=ax[0, 2], label="mean cos(v, toward source)"); ax[0, 2].set_title("chemotaxis index: phase x time", fontsize=9)
    ax[1, 0].plot(dtab.index, dtab.v_dot_g, "o-", label="cells move toward denser areas"); ax[1, 0].plot(dtab.index, dtab.wave_from_dense, "s-", label="waves come from denser areas")
    ax[1, 0].plot(dtab.index, dtab.A, "^-", label="cells move toward wave source"); ax[1, 0].axhline(0, color="k", lw=.6); ax[1, 0].set_xlabel("frame"); ax[1, 0].set_ylabel("mean cosine"); ax[1, 0].legend(fontsize=7)
    ax[1, 0].set_title("density pull vs wave over time", fontsize=9)
    if len(ctab):
        xx_ = np.arange(len(ctab)); ax[1, 1].bar(xx_ - .2, ctab.v_to_cluster, .4, label="toward nearest cluster"); ax[1, 1].bar(xx_ + .2, ctab.A_toward_source, .4, label="toward wave source")
        ax[1, 1].set_xticks(xx_); ax[1, 1].set_xticklabels(ctab.index, fontsize=7); ax[1, 1].set_xlabel("distance to nearest persistent cluster (px)"); ax[1, 1].set_ylabel("mean cosine"); ax[1, 1].legend(fontsize=7)
        ax[1, 1].set_title("cluster pull vs wave by distance", fontsize=9)
    ax[1, 2].plot(x_, btab.d_occupancy_dt * 1000, "o-", label="d(occupancy)/dt"); ax[1, 2].fill_between(x_, (btab.ctrl_d_occ_mean - 2 * btab.ctrl_d_occ_sd) * 1000, (btab.ctrl_d_occ_mean + 2 * btab.ctrl_d_occ_sd) * 1000, color="grey", alpha=.3, label="shuffled phase +-2 sd")
    ax[1, 2].axhline(0, color="k", lw=.6); ax[1, 2].set_xlabel("wave phase (deg)"); ax[1, 2].set_ylabel("rate of change of local occupancy (x1e-3 / frame)"); ax[1, 2].legend(fontsize=7)
    ax[1, 2].set_title("does local cell occupancy change in step with the wave?", fontsize=9)
    fig.suptitle(f"{m}: cell motion vs the local cAMP wave (exp 20)", fontsize=11); fig.tight_layout(); fig.savefig(out / "motion_vs_phase.png"); plt.close(fig)
    res = {"provenance": provenance(), "movie": m, "exp19_run": str(R19), "exp17_run": R17, "samples": int(len(v)), "samples_valid": int(v.ok.sum()), "samples_valid_moving": int(len(qm)),
           "mean_A_all": float(qm.A.mean()), "mean_A_rising": float(qm[qm.phase < 0].A.mean()), "mean_A_falling": float(qm[qm.phase >= 0].A.mean()),
           "mean_A_ctrl": float(qc.A_ctrl.mean()), "chemotaxis_vs_phase": ph_tab.round(4).to_dict("records"), "cluster_pull": ctab.reset_index().round(4).to_dict("records"),
           "occupancy_vs_phase": btab.round(6).to_dict("records")}
    dump_json(res, out / "summary.json"); print({k: v_ for k, v_ in res.items() if k.startswith(("mean_A", "samples"))})


if __name__ == "__main__":
    main()
