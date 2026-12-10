"""Experiment 19: a local cAMP-wave phase field from fluorescence sampled only where DIC shows cells.

Problem: a pixel-by-pixel Hilbert transform of the raw fluorescence mixes "the cells here went dark" (cAMP high) with
"a cell moved out of this pixel / there are no cells here" (the RF-DETR/YOLO wave masks fail the same way once
aggregation opens gaps). Cells move ~ one cell width per cAMP period, so the occupant of a pixel changes during the
20-30 min window the Hilbert transform needs.

Method (per movie):
1. Occupancy per frame from DIC: discs of radius OCC_R around every exp 16 cell detection, plus exp 16's cluster
   pixels, minus the exclusion masks.
2. Fluorescence per frame: raw frame, 0.7 px Gaussian, minus local background (20th percentile, ~36 px windows).
3. Patch mean over OCCUPIED pixels only: sums in BLOCK x BLOCK px blocks of (signal x occupancy) and of occupancy,
   each Gaussian-smoothed over SMOOTH blocks; mean = ratio; coverage = occupied fraction.
4. Per patch: R = mean / running median over +-HALF frames; x = -(R - 1) (up = darker = cAMP high); gaps (coverage
   < COV_MIN) linearly bridged for filtering and invalidated afterwards; band-pass (periods 4-12 min); Hilbert ->
   z = A exp(i phi). phi = 0 at the cAMP peak (darkest), phi in (-pi, 0) while cAMP rises.
5. Local wave vector from the complex field: grad phi = Im(conj(z) grad z) / |z|^2 (no unwrapping);
   omega = Im(conj(z) dz/dt) / |z|^2; propagation direction n = -grad phi / |grad phi|; speed = omega / |grad phi|.
6. Coherence per frame: oscillating area fraction, global and local (3 x 3) Kuramoto order, phase singularities
   (plaquettes with winding +-2 pi; spiral cores / wave breaks), direction coherence, median speed and period.
7. Checks: (a) speed and direction from cross-correlation lags between patches 4 blocks apart (no phase used);
   (b) per-cell phases (exp 18 normalised R along exp 17 tracklets) vs the patch phase at the cell.
usage: wave_field.py MOVIE (5_1 | 5_2 | 31_2)
"""
import glob, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi, signal
HERE = Path(__file__).resolve().parent
E16 = HERE.parent / "16-dic-tracking-20261208-0213"; E17 = HERE.parent / "17-dic-linking-fix-20261208-1428"; E18 = HERE.parent / "18-dic-fluorescence-readout-20261208-1450"
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(E16))
from dic_track import load_exclude
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir

OCC_R, BLOCK, SMOOTH, HALF, COV_MIN, A_MIN, MAX_GAP = 3, 8, 1.0, 60, 0.08, 0.05, 10
PMIN, PMAX = 16, 48            # frames: band-pass periods 4-12 min
UM, SEC = 3.731309, 15.0
SPEED_CONV = BLOCK * UM / SEC * 60   # blocks/frame -> um/min
yy, xx = np.mgrid[-OCC_R:OCC_R + 1, -OCC_R:OCC_R + 1]; DISK = np.hypot(xx, yy) <= OCC_R


def patch_series(m, cells, labels, ex):
    F = load_movie(m); T = F.shape[0]; nb = 512 // BLOCK
    num = np.zeros((T, nb, nb), np.float32); den = np.zeros((T, nb, nb), np.float32)
    grp = {f: g[["POSITION_X", "POSITION_Y"]].to_numpy() for f, g in cells.groupby("FRAME")}
    for f in range(T):
        a = ndi.gaussian_filter(np.asarray(F[f]).astype(np.float32), 0.7)
        bg = ndi.zoom(ndi.percentile_filter(a[::4, ::4], 20, size=9), 4, order=1)[:512, :512]
        occ = np.zeros((512, 512), bool); p = grp.get(f)
        if p is not None:
            xi = np.clip(np.round(p[:, 0]).astype(int), 0, 511); yi = np.clip(np.round(p[:, 1]).astype(int), 0, 511); occ[yi, xi] = True
            occ = ndi.binary_dilation(occ, structure=DISK)
        occ |= labels[f] > 0; occ &= ~ex
        o = occ.astype(np.float32)
        num[f] = ((a - bg) * o).reshape(nb, BLOCK, nb, BLOCK).sum(axis=(1, 3)); den[f] = o.reshape(nb, BLOCK, nb, BLOCK).sum(axis=(1, 3))
    num = ndi.gaussian_filter(num, (0, SMOOTH, SMOOTH)); den = ndi.gaussian_filter(den, (0, SMOOTH, SMOOTH))
    return num, den


def bridge(x, ok, max_gap):
    """Linear interpolation over invalid samples along axis 0; returns filled array and mask of samples inside gaps longer than max_gap."""
    T = x.shape[0]; t = np.arange(T); X = x.reshape(T, -1).copy(); O = ok.reshape(T, -1); longgap = np.zeros_like(O)
    for j in range(X.shape[1]):
        o = O[:, j]
        if o.sum() < 2: X[:, j] = 0; longgap[:, j] = True; continue
        X[~o, j] = np.interp(t[~o], t[o], X[o, j])
        lab, n = ndi.label(~o)
        if n:
            sizes = ndi.sum(np.ones(T), lab, range(1, n + 1)); big = np.isin(lab, np.nonzero(sizes > max_gap)[0] + 1); longgap[:, j] = big
            # leading / trailing invalid stretches are not bridged either
            first, last = np.argmax(o), T - 1 - np.argmax(o[::-1]); longgap[:first, j] = True; longgap[last + 1:, j] = True
    return X.reshape(x.shape), longgap.reshape(x.shape)


def cplx_grad(z):
    zx = np.zeros_like(z); zy = np.zeros_like(z); zt = np.zeros_like(z)
    zx[:, :, 1:-1] = (z[:, :, 2:] - z[:, :, :-2]) / 2; zy[:, 1:-1, :] = (z[:, 2:, :] - z[:, :-2, :]) / 2; zt[1:-1] = (z[2:] - z[:-2]) / 2
    a2 = np.abs(z) ** 2 + 1e-12; cz = np.conj(z)
    return np.imag(cz * zx) / a2, np.imag(cz * zy) / a2, np.imag(cz * zt) / a2


def xcorr_lag(a, b, maxlag=12):
    a = a - a.mean(); b = b - b.mean(); best, bl = -np.inf, 0
    cs = np.array([np.dot(a[max(0, -l):len(a) - max(0, l)], b[max(0, l):len(b) - max(0, -l)]) for l in range(-maxlag, maxlag + 1)])
    k = int(np.argmax(cs)); den = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12
    if 0 < k < len(cs) - 1:
        c0, c1, c2 = cs[k - 1], cs[k], cs[k + 1]; d = (c0 - c2) / (2 * (c0 - 2 * c1 + c2)) if (c0 - 2 * c1 + c2) != 0 else 0
    else:
        d = 0
    return k - maxlag + d, cs[k] / den


def main():
    m = sys.argv[1]; out = run_dir(HERE, f"field-{m}"); t0 = time.time()
    R17 = sorted(glob.glob(str(E17 / f"runs/*-{m}_dic-coast5_cap")))[-1]; R16 = sorted(glob.glob(str(E16 / f"runs/*-{m}_dic")))[-1]
    cells = pd.read_parquet(R17 + "/cells.parquet", columns=["ID", "FRAME", "POSITION_X", "POSITION_Y"])
    labels = np.load(R16 + "/labels.npz")["labels"]; ex = load_exclude(m + "_dic"); T = labels.shape[0]; nb = 512 // BLOCK
    num, den = patch_series(m, cells, labels, ex); del labels
    print(f"patches built {time.time() - t0:.0f}s", flush=True)
    area = ndi.gaussian_filter(np.ones((nb, nb), np.float32) * BLOCK * BLOCK, SMOOTH)
    exb = ex.reshape(nb, BLOCK, nb, BLOCK).mean(axis=(1, 3)) > 0.5
    cov = den / area[None]; ok = (cov >= COV_MIN) & ~exb[None]
    mean = np.where(ok, num / np.maximum(den, 1e-6), np.nan)
    fill, longgap = bridge(np.nan_to_num(mean), ok, MAX_GAP)
    F0 = ndi.median_filter(fill, size=(2 * HALF + 1, 1, 1), mode="nearest")
    x = -(fill / np.where(np.abs(F0) > 1e-6, F0, np.nan) - 1); x = np.nan_to_num(x)
    sos = signal.butter(3, [1 / PMAX, 1 / PMIN], btype="band", fs=1.0, output="sos")
    xb = signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)
    z = signal.hilbert(xb, axis=0).astype(np.complex64)
    A = np.abs(z); valid = ok & ~longgap & (A >= A_MIN)
    gx, gy, om = cplx_grad(z)
    vg = valid.copy(); vg[:, :, 1:-1] &= valid[:, :, 2:] & valid[:, :, :-2]; vg[:, 1:-1, :] &= valid[:, 2:, :] & valid[:, :-2, :]; vg[:, :, [0, -1]] = False; vg[:, [0, -1], :] = False
    k = np.hypot(gx, gy); speed = np.where(vg & (k > 1e-3) & (om > 0), om / np.maximum(k, 1e-6) * SPEED_CONV, np.nan)
    nx, ny = -gx / np.maximum(k, 1e-9), -gy / np.maximum(k, 1e-9)
    np.savez_compressed(out / "field.npz", z=z, valid=valid, cov=cov.astype(np.float16), grad_x=gx.astype(np.float16), grad_y=gy.astype(np.float16),
                        omega=om.astype(np.float16), valid_grad=vg, block=BLOCK)
    print(f"field done {time.time() - t0:.0f}s", flush=True)
    # coherence per frame
    ph = np.exp(1j * np.angle(z)); rows = []
    loc = ndi.uniform_filter(np.where(valid, ph.real, 0), (0, 3, 3)) + 1j * ndi.uniform_filter(np.where(valid, ph.imag, 0), (0, 3, 3))
    cnt = ndi.uniform_filter(valid.astype(np.float32), (0, 3, 3)); locR = np.abs(loc) / np.maximum(cnt, 1e-6)
    ang = np.angle(z)
    def wrap(d): return (d + np.pi) % (2 * np.pi) - np.pi
    wind = wrap(ang[:, :-1, 1:] - ang[:, :-1, :-1]) + wrap(ang[:, 1:, 1:] - ang[:, :-1, 1:]) + wrap(ang[:, 1:, :-1] - ang[:, 1:, 1:]) + wrap(ang[:, :-1, :-1] - ang[:, 1:, :-1])
    vp = valid[:, :-1, :-1] & valid[:, :-1, 1:] & valid[:, 1:, :-1] & valid[:, 1:, 1:]
    defects = (np.abs(wind) > np.pi) & vp
    field_area = (~exb).sum()
    for f in range(T):
        v = valid[f]; n = int(v.sum()); g = vg[f]
        rows.append({"FRAME": f, "osc_area_frac": n / field_area, "occupied_area_frac": float((ok[f]).sum() / field_area),
                     "kuramoto_global": float(np.abs(ph[f][v].mean())) if n else np.nan, "kuramoto_local": float(np.median(locR[f][v & (cnt[f] > 0.5)])) if n else np.nan,
                     "defects_per_1000_patches": float(1000 * defects[f].sum() / max(vp[f].sum(), 1)),
                     "dir_coherence": float(np.hypot(nx[f][g].mean(), ny[f][g].mean())) if g.sum() else np.nan,
                     "speed_med_um_min": float(np.nanmedian(speed[f])) if np.isfinite(speed[f]).any() else np.nan,
                     "period_med_min": float(np.median(2 * np.pi / om[f][v & (om[f] > 0)]) * SEC / 60) if (v & (om[f] > 0)).any() else np.nan})
    met = pd.DataFrame(rows); met.to_csv(out / "coherence.csv", index=False)
    # (a) cross-correlation speed check on a sub-grid, windows of 120 frames every 100 frames
    chk = []; d = 4
    for tc in range(100, T - 100, 100):
        sl = slice(tc - 60, tc + 60)
        for i in range(2, nb - 2 - d, 3):
            for j in range(2, nb - 2 - d, 3):
                if not (valid[sl, i, j].mean() > 0.9 and valid[sl, i, j + d].mean() > 0.9 and valid[sl, i + d, j].mean() > 0.9): continue
                lx, cx = xcorr_lag(xb[sl, i, j], xb[sl, i, j + d]); ly, cy = xcorr_lag(xb[sl, i, j], xb[sl, i + d, j])
                if min(cx, cy) < 0.5: continue
                s = np.array([lx, ly]) / d                                   # frames per block (slowness)
                if np.hypot(*s) < 1e-3: continue
                spd = 1 / np.hypot(*s) * SPEED_CONV; dirx, diry = s / np.hypot(*s)
                gsl = vg[sl, i, j]; pn = np.array([nx[sl, i, j][gsl].mean(), ny[sl, i, j][gsl].mean()]) if gsl.any() else np.array([np.nan, np.nan])
                chk.append({"t": tc, "i": i, "j": j, "xcorr_speed": spd, "phase_speed": float(np.nanmedian(speed[sl, i, j])) if np.isfinite(speed[sl, i, j]).any() else np.nan,
                            "cos_dir": float((dirx * pn[0] + diry * pn[1]) / (np.hypot(*pn) + 1e-12)) if np.isfinite(pn).all() else np.nan})
    chk = pd.DataFrame(chk); chk.to_csv(out / "speed_check.csv", index=False)
    # (b) per-cell phase vs patch phase
    E = sorted(glob.glob(str(E18 / f"runs/*-normalize-{m}-smooth5")))[-1]
    s = pd.read_parquet(E + "/normalized.parquet", columns=["TL", "FRAME", "POSITION_X", "POSITION_Y", "R"]).sort_values(["TL", "FRAME"])
    cc = []
    for tl, g in s.groupby("TL"):
        if len(g) < 200 or g.FRAME.diff().max() != 1: continue
        xc = -(g.R.to_numpy() - 1); zc = signal.hilbert(signal.sosfiltfilt(sos, xc - xc.mean()))
        f_ = g.FRAME.to_numpy(); bi = np.clip((g.POSITION_Y.to_numpy() // BLOCK).astype(int), 0, nb - 1); bj = np.clip((g.POSITION_X.to_numpy() // BLOCK).astype(int), 0, nb - 1)
        sel = valid[f_, bi, bj] & (np.abs(zc) >= A_MIN); sel[:30] = False; sel[-30:] = False
        if sel.sum() < 30: continue
        dphi = np.angle(zc[sel] * np.conj(z[f_[sel], bi[sel], bj[sel]]))
        cc.append(pd.DataFrame({"TL": tl, "FRAME": f_[sel], "dphi": dphi}))
    cc = pd.concat(cc, ignore_index=True) if cc else pd.DataFrame(columns=["TL", "FRAME", "dphi"])
    cc.to_parquet(out / "cell_vs_patch_phase.parquet")
    res = {"provenance": provenance(), "movie": m, "exp17_run": R17, "exp16_run": R16, "exp18_run": E, "seconds": time.time() - t0,
           "params": {"OCC_R": OCC_R, "BLOCK": BLOCK, "SMOOTH": SMOOTH, "HALF": HALF, "COV_MIN": COV_MIN, "A_MIN": A_MIN, "MAX_GAP": MAX_GAP, "PMIN": PMIN, "PMAX": PMAX},
           "osc_area_frac_mean": float(met.osc_area_frac.mean()),
           "speed_um_min_median_all": float(np.nanmedian(speed)), "period_min_median": float(met.period_med_min.median()),
           "xcorr_check": {"n": len(chk), "xcorr_speed_med": float(chk.xcorr_speed.median()) if len(chk) else None, "phase_speed_med": float(chk.phase_speed.median()) if len(chk) else None,
                           "ratio_med": float((chk.phase_speed / chk.xcorr_speed).median()) if len(chk) else None, "cos_dir_med": float(chk.cos_dir.median()) if len(chk) else None,
                           "frac_cos_gt_0.7": float((chk.cos_dir > 0.7).mean()) if len(chk) else None},
           "cell_vs_patch": {"n": len(cc), "tracklets": int(cc.TL.nunique()) if len(cc) else 0, "median_abs_dphi_deg": float(np.degrees(np.median(np.abs(cc.dphi)))) if len(cc) else None,
                             "frac_within_45deg": float((np.abs(cc.dphi) < np.pi / 4).mean()) if len(cc) else None}}
    dump_json(res, out / "summary.json"); print({k: v for k, v in res.items() if k not in ("provenance",)})


if __name__ == "__main__":
    main()
