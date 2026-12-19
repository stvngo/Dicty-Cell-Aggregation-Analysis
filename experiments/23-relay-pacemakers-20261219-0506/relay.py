"""Experiment 23, part B: cell-to-cell relay, refractoriness and pacemaker cells.

Firing events: per-cell phase from exp 18's normalised readout along exp 17 tracklets (>= 200 contiguous frames),
band-pass 4-12 min, Hilbert; a firing = upward zero crossing of the phase (the cell's cAMP peak), kept if the cell's
amplitude >= its noise level (95th pct of the same with the series permuted in time, pooled per movie) and the field
there is validated (exp 21 V2 + leave-one-out ring available).
1. Relay: pairs of firings of different cells within 100 px and +-12 frames (about half a period); lag dt = t_j - t_i
   vs separation along the local propagation direction s = (r_j - r_i) . n_i (exp 21 V2 directions, W 7). Slope of
   median dt vs s -> cell-level relay speed, per 500-frame window, vs the field speed (exp 21 windows_v2.csv).
   Control: every cell's firing train shifted by a random lag (+-3 periods).
2. Refractoriness: inter-firing intervals of each cell (consecutive firings, both valid); hazard h(tau) = f(tau) / S(tau).
3. Pacemaker cells: lead of a cell over its surroundings at each firing = -phase of the leave-one-out ring field there
   (> 0: the cell fires before its surroundings). Split-half reliability across cells with >= 8 firings (odd vs even
   firings); and correlation of each cell's mean lead with the source score at its mean position (part A), to tell
   location (sitting near a wave source) from an intrinsic pacemaker property.
usage: relay.py MOVIE [band=PMIN,PMAX]  (frames; default 16,48 = 4-12 min; band=8,60 tests whether the refractory edge is set by the filter)"""
import sys, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import signal, stats
HERE = Path(__file__).resolve().parent; EXP = HERE.parent; E21 = EXP / "21-phase-qc-20261219-0336"
sys.path.insert(0, str(E21)); sys.path.insert(0, str(EXP))
import qc_lib as Q
from dictytrack.run import dump_json, provenance, run_dir
_kw = dict(a.split("=") for a in sys.argv[2:]); PMIN, PMAX = (int(v) for v in _kw.get("band", "16,48").split(","))   # frames; default 4-12 min
SOS = signal.butter(3, [1 / PMAX, 1 / PMIN], btype="band", fs=1.0, output="sos"); PXF = 3.731309 / 15 * 60   # px/frame -> um/min


def firings(m, rng):
    E = Q.latest(Q.E18 / f"runs/*-normalize-{m}-smooth5")
    s = pd.read_parquet(E + "/normalized.parquet", columns=["TL", "FRAME", "POSITION_X", "POSITION_Y", "R"]).sort_values(["TL", "FRAME"])
    ev, null = [], []
    for tl, g in s.groupby("TL"):
        if len(g) < 200 or g.FRAME.diff().max() != 1: continue
        x = -(g.R.to_numpy() - 1); x = x - x.mean(); z = signal.hilbert(signal.sosfiltfilt(SOS, x)); A = np.abs(z); ph = np.angle(z)
        null.append(np.abs(signal.hilbert(signal.sosfiltfilt(SOS, rng.permutation(x))))[30:-30])
        k = np.nonzero((ph[:-1] < 0) & (ph[1:] >= 0) & (ph[1:] - ph[:-1] < np.pi))[0] + 1      # upward zero crossing (not the +-pi wrap)
        k = k[(k >= 30) & (k < len(g) - 30)]
        if len(k) == 0: continue
        ev.append(pd.DataFrame({"TL": tl, "FRAME": g.FRAME.to_numpy()[k], "x": g.POSITION_X.to_numpy()[k], "y": g.POSITION_Y.to_numpy()[k], "A": A[k],
                                "t0": g.FRAME.iloc[0], "t1": g.FRAME.iloc[-1]}))
    ev = pd.concat(ev, ignore_index=True); A95 = float(np.percentile(np.concatenate(null), 95))
    return ev, A95


def pair_lags(ev, ux, uy, shift=None):
    """For every firing i: other cells' firings within 100 px and +-12 frames. Returns arrays (s along n_i, distance, dt)."""
    t = ev.FRAME.to_numpy() + (shift if shift is not None else 0); o = np.argsort(t); t = t[o]
    x, y, tl = ev.x.to_numpy()[o], ev.y.to_numpy()[o], ev.TL.to_numpy()[o]
    bi = np.clip((y // 8).astype(int), 0, 63); bj = np.clip((x // 8).astype(int), 0, 63); tt = np.clip(ev.FRAME.to_numpy()[o], 0, ux.shape[0] - 1)
    nX, nY = ux[tt, bi, bj], uy[tt, bi, bj]
    S, D, DT = [], [], []
    lo = np.searchsorted(t, t - 12); hi = np.searchsorted(t, t + 12, side="right")
    for i in range(len(t)):
        if not np.isfinite(nX[i]): continue
        j = np.arange(lo[i], hi[i]); j = j[(tl[j] != tl[i])]
        if len(j) == 0: continue
        dx, dy = x[j] - x[i], y[j] - y[i]; d = np.hypot(dx, dy); k = d <= 100
        if not k.any(): continue
        S.append(dx[k] * nX[i] + dy[k] * nY[i]); D.append(d[k]); DT.append((t[j] - t[i])[k])
    return np.concatenate(S), np.concatenate(D), np.concatenate(DT)


def slope_fit(s, dt):
    bins = np.arange(-100, 101, 10); mid = (bins[:-1] + bins[1:]) / 2; idx = np.digitize(s, bins) - 1
    # MEAN lag per bin (a first version used the median, which is an integer number of frames: slopes were quantised,
    # e.g. several windows gave exactly 388.1 um/min)
    med = np.array([np.mean(dt[idx == b]) if (idx == b).sum() > 50 else np.nan for b in range(len(mid))])
    ok = np.isfinite(med) & (np.abs(mid) <= 60)
    if ok.sum() < 4: return mid, med, np.nan, np.nan
    sl, ic = np.polyfit(mid[ok], med[ok], 1)
    return mid, med, sl, ic


def main():
    m = sys.argv[1]; out = run_dir(HERE, f"relay-{m}" + ("" if (PMIN, PMAX) == (16, 48) else f"-band{PMIN}-{PMAX}")); t0 = time.time(); rng = np.random.default_rng(23)
    ev, A95 = firings(m, rng)
    z = np.load(Q.latest(Q.E19 / f"runs/*-field-{m}") + "/field.npz")["z"]; V = np.load(Q.latest(E21 / f"runs/*-v2-{m}") + "/valid_v2.npz")
    v2, ringok = V["valid_v2"], V["ring_ok"]; zr, cr = Q.ring_field(z, v2); ux, uy, *_ = Q.directions(z, v2, 7); del z
    bi = np.clip((ev.y // 8).astype(int), 0, 63); bj = np.clip((ev.x // 8).astype(int), 0, 63); f = ev.FRAME.to_numpy()
    ev["valid"] = (ev.A >= A95) & v2[f, bi, bj] & ringok[f, bi, bj]; ev["lead"] = -np.angle(zr[f, bi, bj])
    ev.to_parquet(out / "firings.parquet"); evv = ev[ev.valid].reset_index(drop=True)
    print(f"{len(ev)} firings, {len(evv)} valid ({evv.TL.nunique()} cells); A95 {A95:.3f}; {time.time() - t0:.0f}s", flush=True)
    # 1. relay
    s, d, dt = pair_lags(evv, ux, uy); sh = rng.integers(-75, 76, evv.TL.nunique()); shmap = dict(zip(evv.TL.unique(), sh))
    sc, dc, dtc = pair_lags(evv, ux, uy, shift=evv.TL.map(shmap).to_numpy())
    mid, med, sl, ic = slope_fit(s, dt); _, medc, slc, _ = slope_fit(sc, dtc)
    speed_all = (1 / sl) * PXF if sl and sl > 0 else np.nan
    win = []
    wv = pd.read_csv(Q.latest(E21 / f"runs/*-v2-{m}") + "/windows_v2.csv")
    for lo in range(0, int(evv.FRAME.max()) + 1, 500):
        e = evv[(evv.FRAME >= lo) & (evv.FRAME < lo + 500)].reset_index(drop=True)
        if len(e) < 300: continue
        s_, d_, dt_ = pair_lags(e, ux, uy); _, _, sl_, _ = slope_fit(s_, dt_)
        fs = wv[wv.frames.str.split("-").str[0].astype(int).between(lo, lo + 499)].speed_med_um_min.astype(float)
        win.append({"frames": f"{lo}-{lo + 500}", "firings": len(e), "pairs": len(s_), "relay_speed_um_min": (1 / sl_) * PXF if sl_ and sl_ > 0 else np.nan,
                    "field_speed_um_min": float(fs.mean()) if len(fs) else np.nan})
    win = pd.DataFrame(win); win.to_csv(out / "relay_speed_by_window.csv", index=False); print(win.round(1).to_string(index=False))
    # |dt| vs distance (direction-free) and the control
    db = np.arange(0, 101, 10); dmid = (db[:-1] + db[1:]) / 2
    absdt = [np.median(np.abs(dt[(d >= a) & (d < b)])) for a, b in zip(db[:-1], db[1:])]; absdtc = [np.median(np.abs(dtc[(dc >= a) & (dc < b)])) for a, b in zip(db[:-1], db[1:])]
    # 2. refractoriness
    isi = []
    for tl, g in ev.sort_values("FRAME").groupby("TL"):
        fr = g.FRAME.to_numpy(); vv = g.valid.to_numpy(); dd = np.diff(fr); keep = vv[1:] & vv[:-1]; isi.append(dd[keep])
    isi = np.concatenate(isi) if isi else np.array([]); hb = np.arange(0, 61, 2); hist, _ = np.histogram(isi, hb)
    surv = hist[::-1].cumsum()[::-1]; hazard = hist / np.maximum(surv, 1)
    # 3. pacemaker cells
    pc = []
    for tl, g in evv.groupby("TL"):
        if len(g) < 8: continue
        L = g.lead.to_numpy(); circ = lambda a: float(np.angle(np.mean(np.exp(1j * a))))
        pc.append({"TL": tl, "n": len(g), "lead_mean": circ(L), "lead_odd": circ(L[0::2]), "lead_even": circ(L[1::2]), "x": g.x.mean(), "y": g.y.mean(), "f": g.FRAME.mean()})
    pc = pd.DataFrame(pc)
    rel = float(stats.spearmanr(pc.lead_odd, pc.lead_even)[0]) if len(pc) > 20 else np.nan
    perm = [stats.spearmanr(pc.lead_odd, rng.permutation(pc.lead_even.to_numpy()))[0] for _ in range(500)] if len(pc) > 20 else []
    srcr = np.nan
    try:
        mp = np.load(Q.latest(HERE / f"runs/*-origins-{m}") + "/maps.npz"); keys = sorted(int(k[4:]) for k in mp.files if k.startswith("src_"))
        sv = []
        for r in pc.itertuples():
            k = max([kk for kk in keys if kk <= r.f] or [keys[0]]); sv.append(mp[f"src_{k}"][int(min(r.y // 8, 63)), int(min(r.x // 8, 63))])
        pc["source_score"] = sv; okk = np.isfinite(pc.source_score); srcr = float(stats.spearmanr(pc.lead_mean[okk], pc.source_score[okk])[0])
    except Exception as e_:
        print("source-score lookup skipped:", e_)
    # regional vs individual: correlation of a cell's mean lead with the mean lead of OTHER pacemaker-analysis cells within
    # 40 px of its mean position (and active within 250 frames). High -> the lead is a property of the region (or a
    # regional field bias), low -> individual.
    from scipy.spatial import cKDTree as _K
    nb_lead = np.full(len(pc), np.nan)
    if len(pc) > 20:
        tr_ = _K(pc[["x", "y"]].to_numpy()); P = pc[["x", "y", "f", "lead_mean"]].to_numpy()
        for i, idx in enumerate(tr_.query_ball_point(P[:, :2], 40)):
            idx = [j for j in idx if j != i and abs(P[j, 2] - P[i, 2]) < 250]
            if len(idx) >= 2: nb_lead[i] = np.angle(np.mean(np.exp(1j * P[idx, 3])))
    pc["neighbour_lead"] = nb_lead; okn = np.isfinite(nb_lead)
    regional = float(stats.spearmanr(pc.lead_mean[okn], pc.neighbour_lead[okn])[0]) if okn.sum() > 20 else np.nan
    pc.to_csv(out / "pacemaker_cells.csv", index=False)
    # figures
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.8), dpi=95)
    ax[0].plot(mid, med, "o-", label=f"real: slope {sl:.3f} frames/px -> {speed_all:.0f} um/min"); ax[0].plot(mid, medc, "s--", color="grey", label=f"control (firing trains shifted): slope {slc:.3f}")
    ax[0].axhline(0, color="k", lw=.6); ax[0].axvline(0, color="k", lw=.6); ax[0].set_xlabel("separation along the wave direction (px; + = downstream)"); ax[0].set_ylabel("mean firing lag (frames)")
    ax[0].legend(fontsize=7); ax[0].set_title("relay: do cells downstream fire later?", fontsize=9)
    ax[1].plot(dmid, absdt, "o-", label="real"); ax[1].plot(dmid, absdtc, "s--", color="grey", label="control"); ax[1].set_xlabel("distance between cells (px)"); ax[1].set_ylabel("median |firing lag| (frames)")
    ax[1].legend(fontsize=7); ax[1].set_title("lag grows with distance?", fontsize=9)
    ax[2].bar((hb[:-1] + 1) * 15 / 60, hist, width=.45, label="inter-firing intervals"); a2 = ax[2].twinx(); a2.plot((hb[:-1] + 1) * 15 / 60, hazard, "C3o-", ms=3); a2.set_ylabel("hazard (per 2 frames)", color="C3")
    ax[2].set_xlabel("time since the cell's previous firing (min)"); ax[2].set_ylabel("count"); ax[2].set_title("refractoriness", fontsize=9)
    if len(pc):
        ax[3].scatter(np.degrees(pc.lead_odd), np.degrees(pc.lead_even), s=4, alpha=.4); ax[3].set_xlabel("lead over surroundings, odd firings (deg)"); ax[3].set_ylabel("even firings (deg)")
        ax[3].set_title(f"pacemaker consistency: split-half rho {rel:.2f} (perm. 95% {np.percentile(perm, 97.5):.2f}); vs source score rho {srcr:.2f}; vs neighbours rho {regional:.2f}", fontsize=8)
    fig.suptitle(f"{m}: relay, refractoriness and pacemaker cells (exp 23)", fontsize=10); fig.tight_layout(); fig.savefig(out / "relay.png"); plt.close(fig)
    res = {"provenance": provenance(), "movie": m, "band_frames": [PMIN, PMAX], "seconds": time.time() - t0, "A95_cell": A95, "firings": int(len(ev)), "firings_valid": int(len(evv)), "cells": int(evv.TL.nunique()),
           "pairs": int(len(s)), "relay_slope_frames_per_px": float(sl), "relay_intercept_frames": float(ic), "relay_speed_um_min": float(speed_all), "control_slope": float(slc),
           "relay_by_window": win.to_dict("records"), "abs_lag_vs_distance": {"d_mid": dmid.tolist(), "real": absdt, "control": absdtc},
           "isi_median_min": float(np.median(isi) * 15 / 60) if len(isi) else None, "isi_p05_min": float(np.percentile(isi, 5) * 15 / 60) if len(isi) else None,
           "hazard": dict(zip(((hb[:-1] + 1) * 15 / 60).round(2).tolist(), hazard.round(4).tolist())),
           "pacemaker": {"cells": int(len(pc)), "split_half_rho": rel, "perm_95": float(np.percentile(perm, 97.5)) if perm else None, "lead_vs_source_rho": srcr, "lead_vs_neighbour_lead_rho": regional,
                         "median_lead_deg": float(np.degrees(np.median(pc.lead_mean))) if len(pc) else None}}
    dump_json(res, out / "summary.json"); print({k: v for k, v in res.items() if k not in ("provenance", "hazard", "relay_by_window", "abs_lag_vs_distance")})


if __name__ == "__main__":
    main()
