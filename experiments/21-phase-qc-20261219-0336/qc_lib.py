"""Shared functions for experiment 21 (phase quality control). Recomputes exp 19's patch field with variable
parameters by calling exp 19's own functions (imported, not modified; module constants overridden in memory only)."""
from __future__ import annotations
import glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi, signal
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
E16, E17, E18 = EXP / "16-dic-tracking-20261208-0213", EXP / "17-dic-linking-fix-20261208-1428", EXP / "18-dic-fluorescence-readout-20261208-1450"
E19, E20 = EXP / "19-wave-phase-field-20261210-0458", EXP / "20-motion-vs-wave-phase-20261210-0516"
for p in (EXP, E16, E19):
    sys.path.insert(0, str(p))
import wave_field as WF          # exp 19
from dic_track import load_exclude
UM, SEC = 3.731309, 15.0
NB = 12; EDGES = np.linspace(-np.pi, np.pi, NB + 1); MID = (EDGES[:-1] + EDGES[1:]) / 2


def latest(pattern):
    return sorted(glob.glob(str(pattern)))[-1]


def exp20_run(m):
    return sorted([r for r in glob.glob(str(E20 / "runs/*")) if re.fullmatch(rf"\d{{8}}-\d{{6}}-{m}", Path(r).name)])[-1]


def compute_field(m, block=8, pmin=16, pmax=48, smooth=1.0, cov_min=0.08, labels=None):
    """Exp 19's field with chosen block size / band. Returns x (normalised, pre-filter), z, ok (occupied), longgap."""
    R17 = latest(E17 / f"runs/*-{m}_dic-coast5_cap"); R16 = latest(E16 / f"runs/*-{m}_dic")
    cells = pd.read_parquet(R17 + "/cells.parquet", columns=["ID", "FRAME", "POSITION_X", "POSITION_Y"])
    if labels is None:
        labels = np.load(R16 + "/labels.npz")["labels"]
    ex = load_exclude(m + "_dic")
    WF.BLOCK, WF.SMOOTH = block, smooth                       # in-memory override; exp 19's file is unchanged
    num, den = WF.patch_series(m, cells, labels, ex)
    nb = 512 // block
    area = ndi.gaussian_filter(np.ones((nb, nb), np.float32) * block * block, smooth)
    exb = ex.reshape(nb, block, nb, block).mean(axis=(1, 3)) > 0.5
    cov = den / area[None]; ok = (cov >= cov_min) & ~exb[None]
    mean = np.where(ok, num / np.maximum(den, 1e-6), np.nan)
    fill, longgap = WF.bridge(np.nan_to_num(mean), ok, WF.MAX_GAP)
    F0 = ndi.median_filter(fill, size=(2 * WF.HALF + 1, 1, 1), mode="nearest")
    x = np.nan_to_num(-(fill / np.where(np.abs(F0) > 1e-6, F0, np.nan) - 1)).astype(np.float32)
    sos = signal.butter(3, [1 / pmax, 1 / pmin], btype="band", fs=1.0, output="sos")
    z = signal.hilbert(signal.sosfiltfilt(sos, x, axis=0), axis=0).astype(np.complex64)
    return {"x": x, "z": z, "ok": ok, "longgap": longgap, "cov": cov, "exb": exb, "block": block, "sos": sos, "labels": labels}


def bandpass_hilbert(x, sos):
    return signal.hilbert(signal.sosfiltfilt(sos, x, axis=0), axis=0).astype(np.complex64)


def local_sync(z, valid):
    """|mean of exp(i phi)| over the 3 x 3 neighbourhood (valid patches only) and the number of valid neighbours."""
    ph = np.exp(1j * np.angle(z)); w = valid.astype(np.float32)
    re_ = ndi.uniform_filter(np.where(valid, ph.real, 0), (0, 3, 3)); im_ = ndi.uniform_filter(np.where(valid, ph.imag, 0), (0, 3, 3))
    cnt = ndi.uniform_filter(w, (0, 3, 3))
    return (np.hypot(re_, im_) / np.maximum(cnt, 1e-6)).astype(np.float32), cnt * 9


def directions(z, valid, W=7):
    """Noise-corrected propagation direction and speed (exp 19 speed_refine: gradient vector averaged over W x W)."""
    gx, gy, om = WF.cplx_grad(z)
    vg = valid.copy(); vg[:, :, 1:-1] &= valid[:, :, 2:] & valid[:, :, :-2]; vg[:, 1:-1, :] &= valid[:, 2:, :] & valid[:, :-2, :]
    vg[:, :, [0, -1]] = False; vg[:, [0, -1], :] = False
    f = lambda a: ndi.uniform_filter(np.where(vg, a, 0).astype(np.float32), (0, W, W)); cnt = ndi.uniform_filter(vg.astype(np.float32), (0, W, W))
    sx, sy, so = f(gx) / np.maximum(cnt, 1e-6), f(gy) / np.maximum(cnt, 1e-6), f(om) / np.maximum(cnt, 1e-6)
    okd = vg & (cnt > 0.5); k = np.hypot(sx, sy)
    ux, uy = np.where(okd, -sx / np.maximum(k, 1e-9), np.nan).astype(np.float32), np.where(okd, -sy / np.maximum(k, 1e-9), np.nan).astype(np.float32)
    return ux, uy, so, k, okd


def defects(z, valid):
    a = np.angle(z); wrap = lambda d: (d + np.pi) % (2 * np.pi) - np.pi
    w = wrap(a[:, :-1, 1:] - a[:, :-1, :-1]) + wrap(a[:, 1:, 1:] - a[:, :-1, 1:]) + wrap(a[:, 1:, :-1] - a[:, 1:, 1:]) + wrap(a[:, :-1, :-1] - a[:, 1:, :-1])
    vp = valid[:, :-1, :-1] & valid[:, :-1, 1:] & valid[:, 1:, :-1] & valid[:, 1:, 1:]
    return (np.abs(w) > np.pi) & vp, vp


def ring_field(z, valid, inner=3, outer=5):
    """Leave-one-out phase: complex sum over the outer x outer neighbourhood minus the inner x inner one (the patch
    itself and its immediate neighbours, which share the focal cell's pixels through the 1-block smoothing)."""
    w = valid.astype(np.float32); zr = np.where(valid, z, 0)
    so = lambda a, n: ndi.uniform_filter(a, (0, n, n)) * n * n
    re_ = so(zr.real.astype(np.float32), outer) - so(zr.real.astype(np.float32), inner)
    im_ = so(zr.imag.astype(np.float32), outer) - so(zr.imag.astype(np.float32), inner)
    cnt = so(w, outer) - so(w, inner)
    return (re_ + 1j * im_).astype(np.complex64), cnt


def circ_shift(a, lags):
    """Circularly shift every patch time series a[:, i, j] by lags[i, j] frames."""
    T = a.shape[0]; idx = (np.arange(T)[:, None, None] + lags[None]) % T
    return np.take_along_axis(a, idx, axis=0)


def chemo_curve(v, phase, valid_at, ux, uy, block, moving_only=True):
    """Mean A = v_hat . (-n_hat) per phase bin for velocity samples v (exp 20 velocity_samples: FRAME, x, y, vx, vy,
    moving); phase / validity / direction looked up at the sample's patch. Returns (table, per-sample frame)."""
    nb = ux.shape[1]
    t = v.FRAME.to_numpy(); bi = np.clip((v.y.to_numpy() // block).astype(int), 0, nb - 1); bj = np.clip((v.x.to_numpy() // block).astype(int), 0, nb - 1)
    nX, nY = ux[t, bi, bj], uy[t, bi, bj]; ph = phase[t, bi, bj]
    ok = valid_at[t, bi, bj] & np.isfinite(nX) & np.isfinite(nY) & np.isfinite(ph)
    if moving_only: ok &= v.moving.to_numpy()
    A = -(v.vx.to_numpy() * nX + v.vy.to_numpy() * nY)
    s = pd.DataFrame({"FRAME": t[ok], "bi": bi[ok], "bj": bj[ok], "phase": ph[ok], "A": A[ok]})
    b = np.clip(((s.phase + np.pi) / (2 * np.pi) * NB).astype(int), 0, NB - 1); s["bin"] = b
    tab = s.groupby("bin").A.agg(["mean", "size"]).reindex(range(NB)); tab.index = np.degrees(MID)
    return tab, s


def block_bootstrap(s, n_boot=300, t_block=200, s_block=16, seed=21):
    """95% CI of mean A per phase bin, resampling space-time blocks (t_block frames x s_block patches) with replacement."""
    rng = np.random.default_rng(seed)
    unit = (s.FRAME // t_block).astype(np.int64) * 10000 + (s.bi // s_block) * 100 + (s.bj // s_block)
    g = s.groupby([unit, s.bin]).A.agg(["sum", "size"]).unstack(fill_value=0)
    S, C = g["sum"].reindex(columns=range(NB), fill_value=0).to_numpy(), g["size"].reindex(columns=range(NB), fill_value=0).to_numpy()
    n = len(S); boots = np.empty((n_boot, NB))
    for b in range(n_boot):
        k = rng.integers(0, n, n); boots[b] = S[k].sum(0) / np.maximum(C[k].sum(0), 1)
    return np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0), n
