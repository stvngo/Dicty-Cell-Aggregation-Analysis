"""Experiment 21: quality control of the exp 19 phase field and of exp 20's phase-conditioned chemotaxis.

Concerns (2026-12-19): (1) a 4-12 min band-pass + Hilbert gives a 'phase' even for noise, and exp 19's validity
(amplitude >= 0.05, a guess) left 50-80% of the field 'valid' before any wave exists; (2) the per-cell check shares
pixels with the cell's own patch; (3) exp 20 reads each cell's phase from its own patch, which the cell's motion
itself perturbs (possible circularity); (4) no uncertainty for correlated samples; (5) sensitivity to parameters;
(6) unknown reporter delay.
Tests: null 1 (each patch's normalised series randomly permuted in time -> amplitude of pure noise -> threshold A95);
null 2 (each patch's band-passed series circularly shifted by a random lag -> keeps each patch's oscillation, kills
relations between patches -> threshold R95 on local 3x3 phase agreement). V2 validity = amplitude >= A95 AND local
agreement >= R95 (>= 5 valid neighbours). Leave-one-out phase = complex sum over the 5x5 neighbourhood minus the 3x3.
Chemotaxis curves (exp 20 velocity samples) for: exp 20 as run (V1, own patch), V2 own patch, V2 ring (+ block
bootstrap 95% CI), null 2 phase; sensitivity variants (band 3-15 min, 16 px patches, direction window W 5 / 9).
usage: qc_run.py MOVIE"""
import sys, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import ndimage as ndi, signal
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qc_lib as Q
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
A_MIN_V1 = 0.05


def qc_valid(F, rng):
    z, x, ok, lg = F["z"], F["x"], F["ok"], F["longgap"]; T = z.shape[0]
    base = ok & ~lg; A = np.abs(z)
    # null 1: permute each patch's series in time (white noise, same variance) -> band-pass amplitude of noise
    keys = rng.random(x.shape).astype(np.float32); perm = np.argsort(keys, axis=0)
    zn1 = Q.bandpass_hilbert(np.take_along_axis(x, perm, axis=0), F["sos"]); del keys, perm
    A95 = float(np.percentile(np.abs(zn1)[base], 95)); del zn1
    av = base & (A >= A95)
    lags = rng.integers(200, T - 200, z.shape[1:])
    zn2 = Q.circ_shift(z, lags); avn2 = Q.circ_shift(av, lags)
    L, cnt = Q.local_sync(z, av); Ln2, cntn2 = Q.local_sync(zn2, avn2)
    R95 = float(np.percentile(Ln2[avn2 & (cntn2 >= 5)], 95))
    v2 = av & (L >= R95) & (cnt >= 5); v2n = avn2 & (Ln2 >= R95) & (cntn2 >= 5)
    v1 = base & (A >= A_MIN_V1)
    return {"A95": A95, "R95": R95, "v1": v1, "v2": v2, "v2_null": v2n, "av": av, "L": L, "Ln2": Ln2, "zn2": zn2, "avn2": avn2}


def main():
    m = sys.argv[1]; out = run_dir(HERE, f"qc-{m}"); t0 = time.time(); rng = np.random.default_rng(21)
    F = Q.compute_field(m); z = F["z"]; T, nb, _ = z.shape
    e19 = np.load(Q.latest(Q.E19 / f"runs/*-field-{m}") + "/field.npz"); rep = float((e19["valid"] == (F["ok"] & ~F["longgap"] & (np.abs(z) >= A_MIN_V1))).mean())
    zdiff = float(np.median(np.abs(np.angle(z * np.conj(e19["z"])))[e19["valid"]])); del e19
    print(f"field rebuilt {time.time() - t0:.0f}s; validity identical to exp 19 for {rep:.4f} of patch-frames; median phase diff {zdiff:.2e} rad", flush=True)
    V = qc_valid(F, rng)
    # coherence per frame under V1 / V2 / null
    field_area = (~F["exb"]).sum()
    d1, vp1 = Q.defects(z, V["v1"]); d2, vp2 = Q.defects(z, V["v2"])
    met = pd.DataFrame({"FRAME": np.arange(T), "area_V1": V["v1"].reshape(T, -1).sum(1) / field_area, "area_V2": V["v2"].reshape(T, -1).sum(1) / field_area,
                        "area_V2_null": V["v2_null"].reshape(T, -1).sum(1) / field_area,
                        "defects_V1": 1000 * d1.reshape(T, -1).sum(1) / np.maximum(vp1.reshape(T, -1).sum(1), 1),
                        "defects_V2": 1000 * d2.reshape(T, -1).sum(1) / np.maximum(vp2.reshape(T, -1).sum(1), 1),
                        "sync_local_real": [float(np.median(V["L"][f][V["av"][f]])) if V["av"][f].any() else np.nan for f in range(T)],
                        "sync_local_null": [float(np.median(V["Ln2"][f][V["avn2"][f]])) if V["avn2"][f].any() else np.nan for f in range(T)]})
    met.to_csv(out / "coherence_qc.csv", index=False)
    # directions and phases
    ux1, uy1, *_ = Q.directions(z, V["v1"], 7); ux2, uy2, *_ = Q.directions(z, V["v2"], 7)
    zr, cr = Q.ring_field(z, V["v2"]); ring_ok = cr >= 8
    v = pd.read_parquet(Q.exp20_run(m) + "/velocity_samples.parquet", columns=["FRAME", "x", "y", "vx", "vy", "moving"])
    ph = np.angle(z); curves = {}
    curves["exp20 as run (V1, own patch)"], _ = Q.chemo_curve(v, ph, V["v1"], ux1, uy1, 8)
    curves["V2, own patch"], _ = Q.chemo_curve(v, ph, V["v2"], ux2, uy2, 8)
    curves["V2, leave-one-out ring"], s_ring = Q.chemo_curve(v, np.angle(zr), V["v2"] & ring_ok, ux2, uy2, 8)
    curves["null: phase shifted per patch"], _ = Q.chemo_curve(v, np.angle(V["zn2"]), V["v2"] & V["avn2"], ux2, uy2, 8)
    lo, hi, nunits = Q.block_bootstrap(s_ring)
    # per-cell phase vs own patch vs ring (V2)
    E = Q.latest(Q.E18 / f"runs/*-normalize-{m}-smooth5")
    s = pd.read_parquet(E + "/normalized.parquet", columns=["TL", "FRAME", "POSITION_X", "POSITION_Y", "R"]).sort_values(["TL", "FRAME"])
    cc = []
    for tl, g in s.groupby("TL"):
        if len(g) < 200 or g.FRAME.diff().max() != 1: continue
        xc = -(g.R.to_numpy() - 1); zc = signal.hilbert(signal.sosfiltfilt(F["sos"], xc - xc.mean()))
        f_ = g.FRAME.to_numpy(); bi = np.clip((g.POSITION_Y.to_numpy() // 8).astype(int), 0, nb - 1); bj = np.clip((g.POSITION_X.to_numpy() // 8).astype(int), 0, nb - 1)
        sel = V["v2"][f_, bi, bj] & ring_ok[f_, bi, bj] & (np.abs(zc) >= 0.05); sel[:30] = False; sel[-30:] = False
        if sel.sum() < 30: continue
        cc.append(pd.DataFrame({"own": np.angle(zc[sel] * np.conj(z[f_[sel], bi[sel], bj[sel]])), "ring": np.angle(zc[sel] * np.conj(zr[f_[sel], bi[sel], bj[sel]]))}))
    cc = pd.concat(cc, ignore_index=True) if cc else pd.DataFrame(columns=["own", "ring"])
    # sensitivity variants (ring phase, V2 rule recomputed per variant)
    sens = {}
    for name, kw, W in [("band 3-15 min", dict(pmin=12, pmax=60), 7), ("16 px patches", dict(block=16), 7)]:
        Fv = Q.compute_field(m, labels=F["labels"], **kw); Vv = qc_valid(Fv, np.random.default_rng(22)); b = Fv["block"]
        uxv, uyv, *_ = Q.directions(Fv["z"], Vv["v2"], W if b == 8 else 4); zrv, crv = Q.ring_field(Fv["z"], Vv["v2"])
        sens[name], _ = Q.chemo_curve(v, np.angle(zrv), Vv["v2"] & (crv >= 8), uxv, uyv, b); sens[name + " (A95, R95)"] = (Vv["A95"], Vv["R95"])
        del Fv, Vv, zrv
    for W in (5, 9):
        uxw, uyw, *_ = Q.directions(z, V["v2"], W); sens[f"direction window W = {W}"], _ = Q.chemo_curve(v, np.angle(zr), V["v2"] & ring_ok, uxw, uyw, 8)
    F.pop("labels")
    tab = pd.DataFrame({k: c["mean"] for k, c in curves.items()}); tab["ring_ci_lo"], tab["ring_ci_hi"] = lo, hi; tab["n_ring"] = curves["V2, leave-one-out ring"]["size"]
    for k, c in sens.items():
        if isinstance(c, pd.DataFrame): tab["sens: " + k] = c["mean"]
    tab.index.name = "phase_mid_deg"; tab.to_csv(out / "chemotaxis_qc.csv")
    # ---------------- figures
    fig, ax = plt.subplots(3, 1, figsize=(11, 9.5), dpi=100, sharex=True); sm = lambda c: met[c].rolling(25, center=True, min_periods=5).median()
    ax[0].plot(met.FRAME, sm("area_V1"), label="exp 19 validity (amplitude >= 0.05)"); ax[0].plot(met.FRAME, sm("area_V2"), label="V2: amplitude > noise AND neighbours agree")
    ax[0].plot(met.FRAME, sm("area_V2_null"), label="V2 rule on the shifted null (false positives)"); ax[0].set_ylabel("fraction of field"); ax[0].legend(fontsize=8); ax[0].set_title(f"{m}: where is there a measurable wave?", fontsize=9)
    ax[1].plot(met.FRAME, sm("sync_local_real"), label="real"); ax[1].plot(met.FRAME, sm("sync_local_null"), label="null (patch series shifted)"); ax[1].axhline(V["R95"], color="k", ls=":", lw=.8, label="R95 threshold")
    ax[1].set_ylabel("local phase agreement (3x3)"); ax[1].legend(fontsize=8)
    ax[2].plot(met.FRAME, sm("defects_V1"), label="V1"); ax[2].plot(met.FRAME, sm("defects_V2"), label="V2"); ax[2].set_ylabel("singularities / 1000 patches"); ax[2].set_xlabel("frame"); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "coherence_qc.png"); plt.close(fig)
    Fm = load_movie(m); frames = [150, 1000, int(0.85 * T)]
    fig, ax = plt.subplots(3, 4, figsize=(19, 14.5), dpi=80)
    for r, f in enumerate(frames):
        a = ndi.gaussian_filter(np.asarray(Fm[f]).astype(np.float32), 1.5); ax[r, 0].imshow(a, cmap="gray", vmin=np.percentile(a, 1), vmax=np.percentile(a, 99.5)); ax[r, 0].set_title(f"{m} fluorescence frame {f}", fontsize=9)
        for c, (pz, vv, ttl) in enumerate([(z, V["v1"], "phase, exp 19 validity"), (z, V["v2"], "phase, V2 validity"), (V["zn2"], V["v2_null"], "null (shifted), V2 rule")], start=1):
            ax[r, c].imshow(np.full((nb, nb), .5), cmap="gray", vmin=0, vmax=1); ax[r, c].imshow(np.where(vv[f], np.angle(pz[f]), np.nan), cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi)
            ax[r, c].set_title(f"{ttl}: {vv[f].mean():.0%} valid", fontsize=9)
        for a_ in ax[r]: a_.set_xticks([]); a_.set_yticks([])
    fig.tight_layout(); fig.savefig(out / "phase_maps_qc.png"); plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5), dpi=100); xd = np.degrees(Q.MID)
    for k, c in curves.items():
        ax[0].plot(xd, c["mean"], "o-" if "ring" in k else ".--", ms=4, label=k)
    ax[0].fill_between(xd, lo, hi, color="C2", alpha=.25, label="ring: 95% CI (space-time block bootstrap)")
    om = 2 * np.pi / (6.5 * 60)
    for tau, ls in [(15, ":"), (30, "--"), (60, "-.")]:
        ax[0].axvline(-np.degrees(om * tau), color="grey", ls=ls, lw=.8)
    ax[0].axhline(0, color="k", lw=.6); ax[0].axvline(0, color="k", lw=.6); ax[0].set_xlabel("wave phase (deg; 0 = darkest = cAMP peak if the reporter has no delay)")
    ax[0].set_ylabel("mean cos(velocity, toward source)"); ax[0].legend(fontsize=7); ax[0].set_title("chemotaxis vs phase: QC (grey lines: true cAMP peak if reporter lags 15 / 30 / 60 s)", fontsize=8)
    for k, c in sens.items():
        if isinstance(c, pd.DataFrame): ax[1].plot(xd, c["mean"], ".-", label=k)
    ax[1].plot(xd, curves["V2, leave-one-out ring"]["mean"], "k-", lw=2, label="reference (ring, V2, band 4-12, 8 px, W 7)"); ax[1].axhline(0, color="k", lw=.6)
    ax[1].set_xlabel("wave phase (deg)"); ax[1].legend(fontsize=7); ax[1].set_title("sensitivity", fontsize=9)
    if len(cc):
        ax[2].hist(np.degrees(cc.own), bins=np.linspace(-180, 180, 73), alpha=.6, label=f"own patch (median |d| {np.degrees(np.median(np.abs(cc.own))):.0f} deg)")
        ax[2].hist(np.degrees(cc.ring), bins=np.linspace(-180, 180, 73), alpha=.6, label=f"leave-one-out ring (median |d| {np.degrees(np.median(np.abs(cc.ring))):.0f} deg)")
        ax[2].set_xlabel("cell phase - field phase (deg)"); ax[2].legend(fontsize=8); ax[2].set_title("per-cell vs field phase (V2)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "chemotaxis_qc.png"); plt.close(fig)
    def rf(c):
        x_ = c["mean"].to_numpy(); n_ = c["size"].to_numpy(); r_ = Q.MID < 0
        return {"rising": float(np.nansum(x_[r_] * n_[r_]) / np.nansum(n_[r_])), "falling": float(np.nansum(x_[~r_] * n_[~r_]) / np.nansum(n_[~r_])),
                "peak": float(np.nanmax(x_)), "peak_phase_deg": float(np.degrees(Q.MID[np.nanargmax(x_)])), "min": float(np.nanmin(x_)), "n": int(np.nansum(n_))}
    pre = met.FRAME < 250; coh = (met.FRAME >= 500) & (met.FRAME < 1500)
    res = {"provenance": provenance(), "movie": m, "seconds": time.time() - t0, "reproduces_exp19_validity_frac": rep, "phase_diff_vs_exp19_rad": zdiff,
           "A95_noise": V["A95"], "R95_local_agreement": V["R95"],
           "area_prewave_frames_lt_250": {"V1": float(met.area_V1[pre].mean()), "V2": float(met.area_V2[pre].mean()), "V2_null": float(met.area_V2_null[pre].mean())},
           "area_coherent_500_1500": {"V1": float(met.area_V1[coh].mean()), "V2": float(met.area_V2[coh].mean()), "V2_null": float(met.area_V2_null[coh].mean())},
           "area_all": {"V1": float(met.area_V1.mean()), "V2": float(met.area_V2.mean()), "V2_null": float(met.area_V2_null.mean())},
           "curves": {k: rf(c) for k, c in curves.items()}, "ring_bootstrap_units": int(nunits),
           "ring_ci_at_peak": [float(lo[np.nanargmax(curves["V2, leave-one-out ring"]["mean"].to_numpy())]), float(hi[np.nanargmax(curves["V2, leave-one-out ring"]["mean"].to_numpy())])],
           "ring_ci_falling_min_lo_hi": [float(np.nanmin(lo[Q.MID >= 0])), float(np.nanmax(hi[Q.MID >= 0]))],
           "sensitivity": {k: (rf(c) if isinstance(c, pd.DataFrame) else list(c)) for k, c in sens.items()},
           "cell_vs_field": {"n": len(cc), "median_abs_own_deg": float(np.degrees(np.median(np.abs(cc.own)))) if len(cc) else None,
                             "median_abs_ring_deg": float(np.degrees(np.median(np.abs(cc.ring)))) if len(cc) else None,
                             "frac_ring_within_45": float((np.abs(cc.ring) < np.pi / 4).mean()) if len(cc) else None}}
    dump_json(res, out / "summary.json"); print({k: v_ for k, v_ in res.items() if k not in ("provenance", "curves", "sensitivity")}); print(res["curves"]); print(res["sensitivity"])


if __name__ == "__main__":
    main()
