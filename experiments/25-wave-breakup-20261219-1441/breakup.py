"""Experiment 25: why does the cAMP wave break up?

Exp 19 counted phase singularities on its loose validity, which exp 21 showed is mostly noise late in the movies;
exp 21's V2 validity cannot count them (it requires neighbours to agree, which excludes the patches next to a break
point by construction). Here a dedicated method:
1. Amplitude-valid patches only (exp 19 occupied, no long gap, amplitude >= exp 21's noise level A95; no
   neighbour-agreement requirement). Normalised convolution of the complex field over (2 frames, 1.5 x 1.5 patches):
   zs = G(z * av) / G(av), valid where G(av) >= 0.5. Smoothing annihilates most noise singularities (which come in
   tight, short-lived +- pairs).
2. Singularities = 2 x 2 plaquettes of angle(zs) with winding +-2 pi, all four corners valid; charge +-1.
3. Tracking frame to frame (same charge, <= 1.5 patches): lifetime. Persistent = lifetime >= 10 frames (2.5 min).
4. Null: the same pipeline on the field with every patch's series circularly shifted (exp 21 null 2).
Hypothesis (relay needs cells): waves break at gaps / low density. Tests for persistent real singularities vs all
valid plaquettes of the same frame: local occupancy percentile (0.5 = no enrichment), distance to the nearest gap
(occupied fraction < 0.08); wave speed (exp 21 V2, W 7) vs local occupancy within 500-frame windows; timeline of
persistent singularity density vs gap fraction (lagged correlation).
usage: breakup.py MOVIE [method=plaquette|loop]  (loop: winding around a 5 x 5 perimeter; the core may be low-amplitude)"""
import glob, json, sys, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import ndimage as ndi, stats
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent; EXP = HERE.parent; E21 = EXP / "21-phase-qc-20261219-0336"
sys.path.insert(0, str(E21)); sys.path.insert(0, str(EXP))
import qc_lib as Q
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
METHOD = (dict(a.split('=') for a in sys.argv[2:]).get('method', 'plaquette')); SM = (2.0, 1.5, 1.5); PERSIST = 10; LINK = 1.5; GAP_COV = 0.08; CONV = 8 * 3.731309 / 15 * 60


def smooth_complex(z, av):
    w = av.astype(np.float32); zr = np.where(av, z, 0)
    re_ = ndi.gaussian_filter(zr.real.astype(np.float32), SM); im_ = ndi.gaussian_filter(zr.imag.astype(np.float32), SM); ww = ndi.gaussian_filter(w, SM)
    return ((re_ + 1j * im_) / np.maximum(ww, 1e-6)).astype(np.complex64), ww >= 0.5


def singularities(zs, vs):
    a = np.angle(zs); wrap = lambda d: (d + np.pi) % (2 * np.pi) - np.pi
    w = wrap(a[:, :-1, 1:] - a[:, :-1, :-1]) + wrap(a[:, 1:, 1:] - a[:, :-1, 1:]) + wrap(a[:, 1:, :-1] - a[:, 1:, 1:]) + wrap(a[:, :-1, :-1] - a[:, 1:, :-1])
    vp = vs[:, :-1, :-1] & vs[:, :-1, 1:] & vs[:, 1:, :-1] & vs[:, 1:, 1:]
    q = np.where(vp & (np.abs(w) > np.pi), np.sign(w), 0).astype(np.int8)
    t, i, j = np.nonzero(q)
    return pd.DataFrame({"FRAME": t, "y": i + 1.0, "x": j + 1.0, "charge": q[t, i, j]}), vp      # plaquette centre in patch units (corner grid offset 0.5 -> centre +1)


def singularities_loop(zs, vs, r=2):
    """Winding number around the perimeter of a (2r+1) x (2r+1) square centred on each patch; only the perimeter patches
    must be valid, so the low-amplitude core of a real spiral / break point is allowed (the plaquette version required
    all four corners to be above noise and so could exclude real cores, where the amplitude goes to zero by definition).
    Detections from the same core (adjacent centres) are merged into one per connected component per frame."""
    a = np.angle(zs); T, H, W = a.shape; wrap = lambda d: (d + np.pi) % (2 * np.pi) - np.pi
    per = [(-r, dx) for dx in range(-r, r)] + [(dy, r) for dy in range(-r, r)] + [(r, dx) for dx in range(r, -r, -1)] + [(dy, -r) for dy in range(r, -r, -1)]
    tot = np.zeros((T, H - 2 * r, W - 2 * r), np.float32); ok = np.ones_like(tot, bool)
    seq = per + [per[0]]
    for (y0, x0), (y1, x1) in zip(seq[:-1], seq[1:]):
        A0 = a[:, r + y0:H - r + y0, r + x0:W - r + x0]; A1 = a[:, r + y1:H - r + y1, r + x1:W - r + x1]
        tot += wrap(A1 - A0); ok &= vs[:, r + y0:H - r + y0, r + x0:W - r + x0]
    q = np.where(ok & (np.abs(tot) > np.pi), np.sign(tot), 0).astype(np.int8)
    rows = []
    for f in range(T):
        for ch in (1, -1):
            lab, n = ndi.label(q[f] == ch)
            if n == 0: continue
            com = ndi.center_of_mass(np.ones_like(lab), lab, range(1, n + 1))
            rows += [(f, cy + r + 0.5, cx + r + 0.5, ch) for cy, cx in com]
    vloop = np.zeros(vs.shape, bool); vloop[:, r:H - r, r:W - r] = ok
    return pd.DataFrame(rows, columns=["FRAME", "y", "x", "charge"]), vloop


def track(df):
    df = df.sort_values("FRAME").reset_index(drop=True); df["TID"] = -1; nxt = 0; prev = None
    for f, g in df.groupby("FRAME", sort=True):
        ids = np.full(len(g), -1)
        if prev is not None and prev[0] == f - 1 and len(prev[1]):
            P = prev[1]; tr = cKDTree(P[["x", "y"]].to_numpy()); d, k = tr.query(g[["x", "y"]].to_numpy())
            used = set()
            for n_, (dd, kk) in enumerate(zip(d, k)):
                if dd <= LINK and kk not in used and P.charge.iloc[kk] == g.charge.iloc[n_]: ids[n_] = P.TID.iloc[kk]; used.add(kk)
        new = ids < 0; ids[new] = np.arange(nxt, nxt + new.sum()); nxt += new.sum()
        df.loc[g.index, "TID"] = ids; prev = (f, df.loc[g.index])
    life = df.groupby("TID").FRAME.agg(lambda s: s.max() - s.min() + 1); df["life"] = df.TID.map(life)
    return df


def main():
    m = sys.argv[1]; out = run_dir(HERE, m + ("" if METHOD == "plaquette" else f"-{METHOD}")); t0 = time.time(); rng = np.random.default_rng(25)
    F19 = np.load(Q.latest(Q.E19 / f"runs/*-field-{m}") + "/field.npz"); z, v1, cov = F19["z"], F19["valid"], F19["cov"].astype(np.float32)
    A95 = json.load(open(Q.latest(E21 / f"runs/*-qc-{m}") + "/summary.json"))["A95_noise"]
    av = v1 & (np.abs(z) >= A95); T, nb, _ = z.shape
    detect = singularities if METHOD == 'plaquette' else singularities_loop
    zs, vs = smooth_complex(z, av); sg, vp = detect(zs, vs); sg = track(sg)
    lags = rng.integers(200, T - 200, z.shape[1:]); zn = Q.circ_shift(z, lags); avn = Q.circ_shift(av, lags)
    zsn, vsn = smooth_complex(zn, avn); sgn, vpn = detect(zsn, vsn); sgn = track(sgn); del zn, zsn
    sg.to_parquet(out / "singularities.parquet"); sgn.to_parquet(out / "singularities_null.parquet")
    print(f"singularities: real {len(sg)} ({sg.TID.nunique()} tracks), null {len(sgn)} ({sgn.TID.nunique()} tracks); {time.time() - t0:.0f}s", flush=True)
    # lifetimes
    lr = sg.groupby("TID").life.first(); ln = sgn.groupby("TID").life.first()
    # timeline
    vpa = vp.reshape(T, -1).sum(1); vpna = vpn.reshape(T, -1).sum(1)
    pers = sg[sg.life >= PERSIST]; persn = sgn[sgn.life >= PERSIST]
    dens = np.bincount(pers.FRAME, minlength=T) / np.maximum(vpa, 1) * 1000; densn = np.bincount(persn.FRAME, minlength=T) / np.maximum(vpna, 1) * 1000
    perm_excl = cov.mean(0) < 0.01                                                    # never-occupied patches (masks) are not "gaps"
    covs = ndi.gaussian_filter(cov, (0, 1.5, 1.5)); gap = (covs < GAP_COV) & ~perm_excl[None]
    gapfrac = gap.reshape(T, -1).sum(1) / (~perm_excl).sum()
    # enrichment: occupancy percentile and distance to gap at persistent singularities vs all valid plaquettes of the frame
    pct, dg, dg_rand = [], [], []
    for f, g in pers.groupby("FRAME"):
        valid_pl = vp[f]; ys, xs = np.nonzero(valid_pl)
        if len(ys) < 20: continue
        c_all = covs[f][ys, xs]; ci = covs[f][np.clip(g.y.astype(int), 0, nb - 1), np.clip(g.x.astype(int), 0, nb - 1)]
        pct += [float((c_all < c).mean()) for c in ci]
        if gap[f].any():
            dt = ndi.distance_transform_edt(~gap[f]); dg += list(dt[np.clip(g.y.astype(int), 0, nb - 1), np.clip(g.x.astype(int), 0, nb - 1)])
            k = rng.integers(0, len(ys), min(200, len(ys))); dg_rand += list(dt[ys[k], xs[k]])
    pct = np.array(pct); dg = np.array(dg); dg_rand = np.array(dg_rand)
    # wave speed vs local occupancy (exp 21 V2, W 7), within 500-frame windows
    v2 = np.load(Q.latest(E21 / f"runs/*-v2-{m}") + "/valid_v2.npz")["valid_v2"]; ux, uy, so, k, okd = Q.directions(z, v2, 7)
    spd = np.where(okd & (k > 1e-4) & (so > 0), so / np.maximum(k, 1e-6) * CONV, np.nan); del ux, uy, so, k
    srows = []
    for lo in range(0, T, 500):
        w = slice(lo, min(lo + 500, T)); s_ = spd[w].ravel(); c_ = covs[w].ravel(); ok = np.isfinite(s_)
        if ok.sum() < 2000: continue
        qs = np.quantile(c_[ok], np.linspace(0, 1, 6)); b = np.clip(np.digitize(c_[ok], qs[1:-1]), 0, 4)
        for kk in range(5):
            srows.append({"window": f"{lo}-{lo + 500}", "occ_quintile": kk, "occ_median": float(np.median(c_[ok][b == kk])), "speed_median": float(np.median(s_[ok][b == kk])), "n": int((b == kk).sum())})
    sp = pd.DataFrame(srows); sp.to_csv(out / "speed_vs_occupancy.csv", index=False)
    rho_w = sp.groupby("window").apply(lambda g: stats.spearmanr(g.occ_median, g.speed_median)[0], include_groups=False) if len(sp) else pd.Series(dtype=float)
    # lagged correlation: gap fraction vs persistent density (100-frame bins)
    bins = np.arange(0, T, 100); D = np.array([dens[b:b + 100].mean() for b in bins]); G = np.array([gapfrac[b:b + 100].mean() for b in bins]); Dn = np.array([densn[b:b + 100].mean() for b in bins])
    xc = {}
    for lag in range(-5, 6):
        a_, b_ = (G[:len(G) - lag], D[lag:]) if lag >= 0 else (G[-lag:], D[:len(D) + lag])
        ok = np.isfinite(a_) & np.isfinite(b_); xc[lag] = float(stats.spearmanr(a_[ok], b_[ok])[0]) if ok.sum() > 8 else np.nan
    # figures
    fig, ax = plt.subplots(2, 2, figsize=(14, 9), dpi=95)
    ax[0, 0].hist(lr, bins=np.arange(1, 80, 2), alpha=.6, label=f"real ({len(lr)} tracks)", density=True); ax[0, 0].hist(ln, bins=np.arange(1, 80, 2), alpha=.6, label=f"null ({len(ln)} tracks)", density=True)
    ax[0, 0].set_yscale("log"); ax[0, 0].set_xlabel("singularity lifetime (frames)"); ax[0, 0].legend(fontsize=8); ax[0, 0].axvline(PERSIST, color="k", ls=":"); ax[0, 0].set_title("do break points persist beyond noise?", fontsize=9)
    sm = lambda a: pd.Series(a).rolling(50, center=True, min_periods=10).mean()
    ax[0, 1].plot(sm(dens), label=f"persistent singularities (life >= {PERSIST}) / 1000 valid plaquettes"); ax[0, 1].plot(sm(densn), label="same, null"); ax[0, 1].set_xlabel("frame")
    a2 = ax[0, 1].twinx(); a2.plot(gapfrac, color="C3", lw=.8); a2.set_ylabel("gap fraction (no cells)", color="C3"); ax[0, 1].legend(fontsize=7, loc="upper left"); ax[0, 1].set_title("break points vs gaps over time", fontsize=9)
    if len(pct): ax[1, 0].hist(pct, bins=np.linspace(0, 1, 21), density=True, alpha=.7); ax[1, 0].axhline(1, color="k", ls=":"); ax[1, 0].set_xlabel("local occupancy percentile at persistent break points (0 = emptiest valid spot of the frame)")
    ax[1, 0].set_title(f"are break points in low-density places? median percentile {np.median(pct) if len(pct) else np.nan:.2f} (0.5 = no)", fontsize=9)
    for wn, g in sp.groupby("window"):
        ax[1, 1].plot(g.occ_median, g.speed_median, "o-", ms=3, label=wn)
    ax[1, 1].set_xlabel("local occupied fraction (quintile median)"); ax[1, 1].set_ylabel("wave speed (um/min)"); ax[1, 1].legend(fontsize=6); ax[1, 1].set_title("is the wave slower where cells are sparse?", fontsize=9)
    fig.suptitle(f"{m}: why does the wave break up? (exp 25)", fontsize=11); fig.tight_layout(); fig.savefig(out / "breakup.png"); plt.close(fig)
    # example maps with persistent singularities
    good = pers.groupby("FRAME").size().sort_values().index[-3:].tolist() if len(pers) else []
    if good:
        Fm = load_movie(m); fig, ax = plt.subplots(2, len(good), figsize=(5.5 * len(good), 11), dpi=85, squeeze=False)
        for c, f in enumerate(sorted(good)):
            a = ndi.gaussian_filter(np.asarray(Fm[f]).astype(np.float32), 1.5); ax[0, c].imshow(a, cmap="gray", vmin=np.percentile(a, 1), vmax=np.percentile(a, 99.5)); ax[0, c].set_title(f"{m} fluorescence frame {f}", fontsize=9)
            ax[1, c].imshow(np.full((nb, nb), .5), cmap="gray", vmin=0, vmax=1); ax[1, c].imshow(np.where(vs[f], np.angle(zs[f]), np.nan), cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi)
            ax[1, c].contour(covs[f], levels=[GAP_COV], colors="lime", linewidths=1)
            p = pers[pers.FRAME == f]; ax[1, c].scatter(p.x - 0.5, p.y - 0.5, c=np.where(p.charge > 0, "red", "cyan"), s=40, edgecolors="k")
            ax[1, c].set_title("smoothed phase; dots = persistent break points (red +1, cyan -1); green = gap edge", fontsize=8)
            for a_ in ax[:, c]: a_.set_xticks([]); a_.set_yticks([])
        fig.tight_layout(); fig.savefig(out / "breakpoint_maps.png"); plt.close(fig)
    res = {"provenance": provenance(), "movie": m, "seconds": time.time() - t0, "A95": A95, "params": {"method": METHOD, "smooth": SM, "persist_frames": PERSIST, "link": LINK, "gap_cov": GAP_COV},
           "singularities_real": int(len(sg)), "singularities_null": int(len(sgn)), "tracks_real": int(sg.TID.nunique()), "tracks_null": int(sgn.TID.nunique()),
           "frac_tracks_persistent_real": float((lr >= PERSIST).mean()), "frac_tracks_persistent_null": float((ln >= PERSIST).mean()),
           "persistent_tracks_real": int((lr >= PERSIST).sum()), "persistent_tracks_null": int((ln >= PERSIST).sum()),
           "occupancy_percentile_median": float(np.median(pct)) if len(pct) else None, "occupancy_percentile_n": int(len(pct)),
           "occupancy_percentile_wilcoxon_p_vs_0.5": float(stats.wilcoxon(pct - 0.5).pvalue) if len(pct) > 20 else None,
           "dist_to_gap_median_patches": float(np.median(dg)) if len(dg) else None, "dist_to_gap_random_median": float(np.median(dg_rand)) if len(dg_rand) else None,
           "speed_vs_occupancy_rho_by_window": rho_w.round(3).to_dict(), "gap_vs_breakpoints_lagged_rho (lag in 100-frame bins, + = gaps lead)": xc,
           "density_by_500": {f"{b}-{b + 500}": {"real": float(dens[b:b + 500].mean()), "null": float(densn[b:b + 500].mean()), "gap_frac": float(gapfrac[b:b + 500].mean())} for b in range(0, T, 500)}}
    dump_json(res, out / "summary.json"); print({k: v for k, v in res.items() if k not in ("provenance", "density_by_500")}); print(res["density_by_500"])


if __name__ == "__main__":
    main()
