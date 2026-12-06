"""Synthetic Dictyostelium aggregation movies with known ground truth.

The simulator mimics "Capture 4 - Position 1" as rendered in `highdensity_timeconvol.tif`
(the trial_5 input). It has two parts.

Agents (one step = one frame = 15 s; lengths in px, 3.73 um/px)
--------------------------------------------------------------
* N cells in a square domain larger than the 512 x 512 field of view (margin M), so cells
  enter and leave the view. Cells that leave the domain are removed. Early on, every removed
  cell is replaced by a new one (new CELL_ID) on the upstream (left or bottom) domain edge.
* Motility: persistent random walk (Ornstein-Uhlenbeck velocity, persistence time `persistence`
  frames). The RMS speed follows a schedule (`speed_early` -> `speed_stream`) and is scaled by
  a per-cell lognormal motility factor. All active motion slows down in crowds (`crowd_slowdown`),
  and is capped at `max_step` px/frame.
* Phases (fractions u of the movie, sigmoid ramps): single cells (u < u_stream) -> streaming
  (u_stream..u_cluster; small aggregation sites hand over to the final centres at u_merge) ->
  clusters (u > u_cluster: slower, mounds consolidate).
* Chemotactic drift toward the top-right (`drift_late`) during streaming only.
* Aggregation: attraction toward the nearest of `n_sites` small sites (early streaming), then
  toward the nearest of `n_centers` final centres (which may lie outside the view, so cells
  stream out of it); centre attraction grows near the centre (`center_decay`), which stretches
  incoming groups. A density-gradient term (cells follow the local cell density) acts only
  ACROSS the chemotactic direction while streaming (`density_lateral`), which lines cells up
  into streams, and isotropically with a wider kernel in the cluster phase (clusters merge).
  Velocity alignment with neighbours (`align_k`) while streaming.
* A fraction `frac_loners` of cells never aggregates (slow, dimmer: the faint specks between
  late mounds).
* Short-range mechanics: soft repulsion below `rep_dist` (shrinks from `rep_dist_early` to
  `rep_dist_late` to mimic piling into 3D mounds) and adhesion up to `adh_range`, relaxed in
  `mech_substeps` Jacobi-averaged sub-steps (stable when jammed). Cells may overlap, so several
  cells make one blob, and blobs can split again.

Rendering (per frame, then over time)
-------------------------------------
1. raw: each cell is an anisotropic Gaussian (sigma ~ 1.2 px, elongated along its velocity),
   amplitude A_i (lognormal, in output grey levels; divided by 1 + crowd_dim * n_neighbours),
   optionally dimmed by a travelling cAMP wave (dark band moving top-right -> bottom-left).
   Overlaps add. Plus an out-of-focus haze (gain x Gaussian blur sigma 5 of the cell image),
   background, Gaussian optical blur and Gaussian noise.
2. time convolution as fitted on movie 5_1 (raw vs. its "time_convolution" export, the only
   movie with both): **5 x 5 spatial max filter, then a centred 51-frame temporal box mean**
   (correlation 0.976; see exp 03 calibrate_real.py / kernel_fit.csv).
3. soft saturation `I_sat * tanh(I / I_sat)`, small output noise, round, clip to uint8.

Ground truth
------------
`gt` DataFrame, one row per (cell, frame) with the cell's observed position inside the view:
CELL_ID, FRAME, X, Y (instantaneous position at the frame), X_OBS, Y_OBS (mean position over the
51-frame window = where the time-convolved blob is centred; the metrics use these), RADIUS
(px, 2 sigma), AMP (output grey levels), BRIGHTNESS (peak grey level of the cell if isolated and
static), VIS (fraction of the window the cell stays within the 5 x 5 max-filter footprint of
its observed position), PEAK_SOLO (BRIGHTNESS reduced by smear: background + AMP * VIS, soft
clipped), SPEED (instantaneous px/frame), N_NEIGH (other cells with observed position < 6 px, i.e. sharing a blob), N_NEIGH10 (< 10 px).
LONER (cell never aggregates).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numba as nb
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


@dataclass
class SynthParams:
    n_frames: int = 1000
    size: int = 512
    margin: int = 48
    seed: int = 0
    density: float = 0.0095          # cells / px^2 at t = 0 (whole domain)
    frac_loners: float = 0.06        # cells that never aggregate (slow random walk all movie)
    # appearance
    sigma_mean: float = 1.2          # raw Gaussian sigma (px)
    sigma_sd: float = 0.25
    elong: float = 0.3               # anisotropy at speed >= 1 px/frame (sigma_major/sigma_minor = 1 + 2*elong)
    elong_static: float = 0.15       # anisotropy of a static cell (random orientation)
    amp_median: float = 120.0        # output grey levels above background
    amp_logsd: float = 0.5
    # motility
    persistence: float = 6.0         # frames
    speed_early: float = 0.25        # RMS speed (px/frame) before streaming
    speed_stream: float = 0.45       # RMS speed while streaming
    speed_late: float = 0.08         # RMS speed in the cluster phase
    motility_logsd: float = 0.6
    crowd_slowdown: float = 0.10     # active velocity /= 1 + crowd_slowdown * n_neighbours(< adh_range)
    crowd_dim: float = 0.02          # brightness /= 1 + crowd_dim * n_neighbours (Flamindo2 dims at high cAMP)
    drift_early: float = 0.0
    drift_late: float = 0.12         # px/frame toward the top-right (streaming phase only)
    # schedule (fractions of n_frames)
    u_stream: float = 0.22
    u_merge: float = 0.36            # streaming sites hand over to the final centres
    u_cluster: float = 0.56
    ramp: float = 0.06
    replace_until: float = 0.30      # removed cells are replaced until this fraction
    # aggregation
    n_sites: int = 12                # streaming phase: many small aggregation sites
    site_min_sep: float = 60.0
    site_range: float = 40.0
    site_strength: float = 0.15
    n_centers: int = 5               # merge/cluster phase: final mounds
    align_k: float = 0.3             # streaming: relax velocity toward neighbours' mean step
    align_range: float = 10.0
    loner_speed: float = 0.10        # RMS speed of loners
    loner_amp: float = 0.5           # loners are dimmer (the faint specks left between late mounds)
    center_min_sep: float = 150.0
    center_strength: float = 0.40    # px/frame
    center_range: float = 8.0  
    center_decay: float = 80.0       # attraction x (0.4 + 0.6 exp(-d / decay))
    center_outside: float = 60.0     # centres may lie this far outside the view      # tanh(distance / range)
    density_strength: float = 0.25   # px/frame
    density_lateral: bool = True     # streaming: density attraction only across the chemotactic direction
    density_sigma: float = 6.0       # streaming phase
    density_sigma_late: float = 20.0 # cluster phase (clusters attract each other)
    density_gain: float = 12.0
    rep_dist_early: float = 5.0
    rep_dist_late: float = 3.5
    rep_k: float = 0.25              # per mechanics sub-step (corrections averaged over a cell's contacts)
    mech_substeps: int = 4
    max_step: float = 1.2            # px/frame cap on a cell's displacement (~18 um/min)
    adh_range: float = 7.0
    adh_k: float = 0.06
    # imaging
    background: float = 2.0
    noise_raw: float = 3.5
    blur: float = 0.7
    haze_gain: float = 1.2           # out-of-focus glow: + gain * GaussianBlur(cells, haze_sigma)
    haze_sigma: float = 5.0
    max_filter: int = 5
    t_kernel: str = "box"            # "box" | "gauss" | "none"
    t_width: int = 51                # box width or 3*sigma for "gauss"
    wave_depth: float = 0.5          # 0 disables
    wave_period: float = 28.0        # frames (~7 min)
    wave_speed: float = 4.0          # px/frame
    i_sat: float = 260.0
    noise_out: float = 0.8

    def to_dict(self):
        return asdict(self)


PRESETS = {
    # the default: single cells -> streams -> clusters, compressed into 1000 frames
    "full": dict(),
    # dense single-cell carpet only (real frames 0-900): weak motion, no aggregation
    "early": dict(n_frames=600, u_stream=2.0, u_cluster=3.0, replace_until=2.0),
    # tiny, for tests
    "tiny": dict(n_frames=120, size=128, margin=24, n_centers=1, center_min_sep=0.0, n_sites=3, site_min_sep=20.0),
}


def preset(name: str, **kw) -> SynthParams:
    d = dict(PRESETS[name]); d.update(kw)
    return SynthParams(**d)


def _sig(u, u0, w):
    return 1.0 / (1.0 + math.exp(-(u - u0) / max(w, 1e-6)))


def schedule(p: SynthParams, t: int, n_total: int) -> dict:
    u = t / max(n_total - 1, 1)
    s = _sig(u, p.u_stream, p.ramp)     # streaming on
    c = _sig(u, p.u_cluster, p.ramp)    # cluster phase on
    m = _sig(u, p.u_merge, p.ramp)      # sites -> final centres
    speed = p.speed_early + (p.speed_stream - p.speed_early) * s
    speed = speed + (p.speed_late - speed) * c
    return {
        "u": u, "stream": s, "cluster": c, "speed": speed,
        "drift": (p.drift_early + (p.drift_late - p.drift_early) * s) * (1 - c),
        "density_sigma": p.density_sigma + (p.density_sigma_late - p.density_sigma) * c,
        "site": p.site_strength * s * (1 - m),
        "center": p.center_strength * s * (0.5 + 0.5 * m),
        "density": p.density_strength * s,
        "rep_dist": p.rep_dist_early + (p.rep_dist_late - p.rep_dist_early) * c,
        "adh": p.adh_k * (0.3 + 0.7 * s),
        "align": p.align_k * s * (1 - c),
        "replace": u < p.replace_until,
    }


# ------------------------------------------------------------------ agents
def simulate(p: SynthParams, n_pad: int | None = None, log=print) -> dict:
    """Run the agents for n_frames + 2*pad frames (pad = t_width // 2, so every output frame
    has a full temporal window). Returns per-step arrays and per-cell attributes."""
    rng = np.random.default_rng(p.seed)
    pad = (p.t_width // 2 if p.t_kernel != "none" else 0) if n_pad is None else n_pad
    T = p.n_frames + 2 * pad
    lo, hi = -p.margin, p.size - 1 + p.margin
    L = hi - lo
    n0 = int(round(p.density * L * L))

    # per-cell attribute store (grows with spawns)
    attrs = {k: [] for k in ("sigma", "amp", "mot", "aniso0", "theta0", "loner")}

    def new_cells(k):
        start = len(attrs["sigma"])
        attrs["sigma"].extend(np.clip(rng.normal(p.sigma_mean, p.sigma_sd, k), 0.6, 2.5))
        amp = p.amp_median * np.exp(rng.normal(0, p.amp_logsd, k))
        m = np.exp(rng.normal(0, p.motility_logsd, k)); m /= np.exp(p.motility_logsd ** 2 / 2)
        attrs["mot"].extend(m)
        attrs["aniso0"].extend(rng.uniform(0, p.elong_static, k))
        attrs["theta0"].extend(rng.uniform(0, np.pi, k))
        lon = rng.random(k) < p.frac_loners
        attrs["loner"].extend(lon)
        attrs["amp"].extend(np.where(lon, p.loner_amp, 1.0) * amp)
        return np.arange(start, start + k)

    ids = new_cells(n0)
    pos = rng.uniform(lo, hi, (n0, 2))
    vel = np.zeros((n0, 2))
    last = np.zeros((n0, 2))                                 # previous total step
    # centres: random in the view, mutually >= center_min_sep apart
    def scatter(k, sep, lo_, hi_):
        out, tries = [], 0
        while len(out) < k and tries < 20000:
            c = rng.uniform(lo_, hi_, 2)
            if all(np.hypot(*(c - d)) >= sep for d in out):
                out.append(c)
            tries += 1
        return np.array(out).reshape(-1, 2)
    centers = scatter(p.n_centers, p.center_min_sep, -p.center_outside, p.size + p.center_outside)
    sites = scatter(p.n_sites, p.site_min_sep, lo + 10, hi - 10)
    tr_dir = np.array([1.0, -1.0]) / math.sqrt(2)          # top-right in image coords (y down)

    nb_ = 4.0                                                # density grid bin (px)
    nbins = int(math.ceil(L / nb_)) + 1
    steps_id, steps_xy, steps_v, steps_nn = [], [], [], []

    def attract(targets, strength, rng_, decay=None):
        """Unit vector to the nearest target x strength x tanh(d / rng_); with `decay`, x (0.4 + 0.6 exp(-d/decay))
        (cells speed up near the centre, which stretches the incoming groups into streams)."""
        d = targets[None, :, :] - pos[:, None, :]
        dist = np.hypot(d[..., 0], d[..., 1])
        k = dist.argmin(1)
        dv = d[np.arange(len(pos)), k]; dd = dist[np.arange(len(pos)), k]
        sp = strength * np.tanh(dd / rng_)
        if decay:
            sp = sp * (0.4 + 0.6 * np.exp(-dd / decay))
        return (sp / np.maximum(dd, 1e-6))[:, None] * dv

    for t in range(T):
        sc = schedule(p, t, T)
        n = len(ids)
        mot = np.asarray(attrs["mot"])[ids]
        social = ~np.asarray(attrs["loner"], bool)[ids]
        # neighbours (for crowding and mechanics)
        tree = cKDTree(pos)
        pairs = tree.query_pairs(max(p.adh_range, sc["rep_dist"]), output_type="ndarray")
        nn = np.bincount(pairs.ravel(), minlength=n) if len(pairs) else np.zeros(n, int)
        # OU velocity
        sd = np.where(social, sc["speed"], p.loner_speed) / math.sqrt(2)   # per-component stationary sd
        vel += -vel / p.persistence + math.sqrt(2.0 / p.persistence) * sd[:, None] * rng.standard_normal((n, 2))
        if sc["align"] > 1e-4:
            ap = tree.query_pairs(p.align_range, output_type="ndarray")
            if len(ap):
                S = np.zeros((n, 2)); C = np.zeros(n)
                np.add.at(S, ap[:, 0], last[ap[:, 1]]); np.add.at(S, ap[:, 1], last[ap[:, 0]])
                np.add.at(C, ap.ravel(), 1)
                has = (C > 0) & social
                vel[has] += sc["align"] * (S[has] / C[has, None] - vel[has])
        crowd = 1.0 / (1.0 + p.crowd_slowdown * nn)            # every active term slows down in crowds
        step = vel * mot[:, None]
        soc = social[:, None].astype(float)
        step += soc * sc["drift"] * tr_dir
        chem = np.zeros((n, 2))
        if sc["site"] > 1e-4 and len(sites):
            chem += attract(sites, sc["site"], p.site_range)
        if sc["center"] > 1e-4 and len(centers):
            chem += attract(centers, sc["center"], p.center_range, p.center_decay)
        step += soc * chem
        if sc["density"] > 1e-4:
            H, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=nbins, range=[[lo, lo + nbins * nb_]] * 2)
            H = gaussian_filter(H, sc["density_sigma"] / nb_) / max(n / (nbins * nbins), 1e-9)
            gx, gy = np.gradient(H, nb_)
            ix = np.clip(((pos[:, 0] - lo) / nb_).astype(int), 0, nbins - 1)
            iy = np.clip(((pos[:, 1] - lo) / nb_).astype(int), 0, nbins - 1)
            g = np.c_[gx[ix, iy], gy[ix, iy]] / np.maximum(H[ix, iy], 0.5)[:, None]
            if p.density_lateral:                           # only across the chemotactic direction -> streams
                cm = np.hypot(chem[:, 0], chem[:, 1])
                ch = chem / np.maximum(cm, 1e-9)[:, None]
                lat = (cm > 1e-3)[:, None] * (1.0 - sc["cluster"])
                g = g - lat * (g * ch).sum(1)[:, None] * ch
            gm = np.hypot(g[:, 0], g[:, 1])
            step += soc * sc["density"] * (np.tanh(gm * p.density_gain) / np.maximum(gm, 1e-9))[:, None] * g
        step *= crowd[:, None]
        # active motion is capped at max_step px/frame
        sp = np.hypot(step[:, 0], step[:, 1])
        step *= np.minimum(1.0, p.max_step / np.maximum(sp, 1e-9))[:, None]
        new = pos + step
        # mechanics: repulsion below rep_dist, adhesion up to adh_range, relaxed in a few small sub-steps
        # (one explicit step with many overlapping neighbours over-corrects and makes cells jitter)
        if len(pairs):
            a, b = pairs[:, 0], pairs[:, 1]
            for _ in range(p.mech_substeps):
                dvec = new[b] - new[a]
                dist = np.maximum(np.hypot(dvec[:, 0], dvec[:, 1]), 1e-6)
                u = dvec / dist[:, None]
                f = np.where(dist < sc["rep_dist"], -p.rep_k * (sc["rep_dist"] - dist),
                             sc["adh"] / p.mech_substeps * (dist - sc["rep_dist"]) * (dist < p.adh_range))
                F = np.zeros((n, 2))
                np.add.at(F, a, f[:, None] * u)
                np.add.at(F, b, -f[:, None] * u)
                cnt = np.bincount(pairs[f != 0].ravel(), minlength=n)
                new += F / np.maximum(cnt, 1)[:, None]        # Jacobi average over active contacts: stable when jammed
        step = new - pos
        sp = np.hypot(step[:, 0], step[:, 1])
        step *= np.minimum(1.0, p.max_step / np.maximum(sp, 1e-9))[:, None]
        pos = pos + step
        last = step
        steps_id.append(ids.copy()); steps_xy.append(pos.copy()); steps_v.append(step.copy()); steps_nn.append(nn.astype(np.int16))
        # remove cells that left the domain, replace upstream
        out = (pos[:, 0] < lo) | (pos[:, 0] > hi) | (pos[:, 1] < lo) | (pos[:, 1] > hi)
        if out.any():
            keep = ~out
            ids, pos, vel, last = ids[keep], pos[keep], vel[keep], last[keep]
            k = int(out.sum())
            if sc["replace"]:
                nid = new_cells(k)
                side = rng.random(k) < 0.5
                npos = np.where(side[:, None], np.c_[np.full(k, lo + 0.5), rng.uniform(lo, hi, k)],
                                np.c_[rng.uniform(lo, hi, k), np.full(k, hi - 0.5)])
                ids = np.concatenate([ids, nid]); pos = np.vstack([pos, npos]); vel = np.vstack([vel, np.zeros((k, 2))]); last = np.vstack([last, np.zeros((k, 2))])
        if t % 200 == 0:
            log(f"  sim t={t}/{T} cells={len(ids)} pairs={len(pairs)} speed={sc['speed']:.2f} drift={sc['drift']:.2f}")
    return {"ids": steps_id, "xy": steps_xy, "v": steps_v, "nn": steps_nn, "pad": pad, "T": T, "centers": centers,
            "sites": sites,
            "attrs": {k: np.asarray(v) for k, v in attrs.items()}}


# ------------------------------------------------------------------ rendering
@nb.njit(parallel=True, cache=True)
def _splat(stack, offs, x, y, sxa, sya, th, amp, wave_on, kx, ky, lam, per, depth):
    T, H, W = stack.shape
    for f in nb.prange(T):
        img = stack[f]
        for j in range(offs[f], offs[f + 1]):
            cx, cy = x[j], y[j]
            sa, sb, c, s = sxa[j], sya[j], math.cos(th[j]), math.sin(th[j])
            R = int(math.ceil(3.0 * sa)) + 1
            ix0, ix1 = int(math.floor(cx)) - R, int(math.floor(cx)) + R + 1
            iy0, iy1 = int(math.floor(cy)) - R, int(math.floor(cy)) + R + 1
            if ix1 < 0 or iy1 < 0 or ix0 >= W or iy0 >= H:
                continue
            a = amp[j]
            if wave_on:
                ph = (kx * cx + ky * cy) / lam - f / per
                cw = math.cos(2 * math.pi * ph)
                if cw > 0:
                    a *= 1.0 - depth * cw ** 8                  # narrow dark band
            for iy in range(max(iy0, 0), min(iy1, H)):
                dy = iy - cy
                for ix in range(max(ix0, 0), min(ix1, W)):
                    dx = ix - cx
                    u = c * dx + s * dy
                    v = -s * dx + c * dy
                    img[iy, ix] += a * math.exp(-0.5 * (u * u / (sa * sa) + v * v / (sb * sb)))


def render(p: SynthParams, sim: dict, log=print) -> np.ndarray:
    """Render the (n_frames, size, size) uint8 time-convolved movie."""
    rng = np.random.default_rng(p.seed + 1)
    T, S = sim["T"], p.size
    at = sim["attrs"]
    offs = np.zeros(T + 1, np.int64)
    offs[1:] = np.cumsum([len(i) for i in sim["ids"]])
    ids = np.concatenate(sim["ids"]); xy = np.concatenate(sim["xy"]); v = np.concatenate(sim["v"])
    sp = np.hypot(v[:, 0], v[:, 1])
    an = np.maximum(np.minimum(sp, 1.0) * p.elong, at["aniso0"][ids])
    th = np.where(sp * p.elong > at["aniso0"][ids], np.arctan2(v[:, 1], v[:, 0]), at["theta0"][ids])
    sig = at["sigma"][ids]
    sxa, sya = sig * (1 + an), sig / (1 + an)
    wd = np.array([-0.875, 0.485]); wd /= np.hypot(*wd)        # wave travels toward bottom-left
    stack = np.zeros((T, S, S), np.float32)
    _splat(stack, offs, xy[:, 0].astype(np.float64), xy[:, 1].astype(np.float64), sxa, sya, th,
           at["amp"][ids] / (1.0 + p.crowd_dim * np.concatenate(sim["nn"])), p.wave_depth > 0, wd[0], wd[1],
           p.wave_speed * p.wave_period, p.wave_period, p.wave_depth)
    log("  splatted")
    k = np.ones((p.max_filter, p.max_filter), np.uint8) if p.max_filter > 1 else None
    for f in range(T):
        im = stack[f]
        if p.haze_gain > 0:
            im = im + p.haze_gain * cv2.GaussianBlur(im, (0, 0), p.haze_sigma)
        if p.blur > 0:
            im = cv2.GaussianBlur(im, (0, 0), p.blur)
        im = im + p.background + rng.standard_normal((S, S), dtype=np.float32) * p.noise_raw
        if k is not None:
            im = cv2.dilate(im, k, borderType=cv2.BORDER_REFLECT)
        stack[f] = im
    log("  filtered")
    pad = sim["pad"]
    if p.t_kernel == "box" and p.t_width > 1:
        cs = np.cumsum(stack, axis=0, dtype=np.float64)
        w = p.t_width
        out = np.empty((p.n_frames, S, S), np.float32)
        for f in range(p.n_frames):
            c = f + pad                                      # centre in the padded stack
            a, b = c - w // 2 - 1, c + w // 2
            out[f] = (cs[b] - (cs[a] if a >= 0 else 0.0)) / w
        del cs
    elif p.t_kernel == "gauss":
        from scipy.ndimage import gaussian_filter1d
        out = gaussian_filter1d(stack, p.t_width / 3.0, axis=0)[pad:pad + p.n_frames]
    else:
        out = stack[pad:pad + p.n_frames]
    del stack
    out = p.i_sat * np.tanh(out / p.i_sat) + rng.standard_normal(out.shape, dtype=np.float32) * p.noise_out
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ ground truth
def ground_truth(p: SynthParams, sim: dict, movie: np.ndarray | None = None) -> pd.DataFrame:
    T, pad, S = sim["T"], sim["pad"], p.size
    at = sim["attrs"]
    nc = len(at["sigma"])
    P = np.full((T, nc, 2), np.nan, np.float32)
    V = np.full((T, nc), np.nan, np.float32)
    for t in range(T):
        P[t, sim["ids"][t]] = sim["xy"][t]
        V[t, sim["ids"][t]] = np.hypot(*sim["v"][t].T)
    w = p.t_width if p.t_kernel == "box" else 1
    h = w // 2
    ok = ~np.isnan(P[..., 0])
    Pz = np.where(ok[..., None], P, 0.0).astype(np.float64)
    cs = np.concatenate([np.zeros((1, nc, 2)), np.cumsum(Pz, 0)])
    cn = np.concatenate([np.zeros((1, nc)), np.cumsum(ok, 0)])
    rows = []
    for f in range(p.n_frames):
        t = f + pad
        a, b = max(t - h, 0), min(t + h + 1, T)
        cnt = cn[b] - cn[a]
        alive = ok[t] & (cnt > 0)
        c = np.nonzero(alive)[0]
        mo = (cs[b, c] - cs[a, c]) / cnt[c, None]
        win = P[a:b, c]                                         # (w, n, 2)
        cheb = np.abs(win - mo[None]).max(axis=2)              # Chebyshev distance to observed pos (NaN: absent)
        vis = (cheb <= p.max_filter / 2.0).sum(axis=0) / w
        inside = (mo[:, 0] >= -0.5) & (mo[:, 0] <= S - 0.5) & (mo[:, 1] >= -0.5) & (mo[:, 1] <= S - 0.5)
        c, mo, vis = c[inside], mo[inside], vis[inside]
        rows.append(pd.DataFrame({"CELL_ID": c, "FRAME": f, "X": P[t, c, 0], "Y": P[t, c, 1],
                                  "X_OBS": mo[:, 0], "Y_OBS": mo[:, 1], "VIS": vis, "SPEED": V[t, c]}))
    gt = pd.concat(rows, ignore_index=True)
    gt["RADIUS"] = 2 * at["sigma"][gt.CELL_ID]
    gt["AMP"] = at["amp"][gt.CELL_ID]
    bg = p.background + 1.97 * p.noise_raw * (p.max_filter > 1)   # E[max of 25 N(0,1)] ~ 1.97
    gt["BRIGHTNESS"] = p.i_sat * np.tanh((bg + gt.AMP) / p.i_sat)
    gt["PEAK_SOLO"] = p.i_sat * np.tanh((bg + gt.AMP * gt.VIS) / p.i_sat)
    # crowding: other cells with observed positions within 6 px (blobs merge) and 10 px
    nn = np.zeros(len(gt), np.int32); nn10 = np.zeros(len(gt), np.int32)
    for f, g in gt.groupby("FRAME"):
        xy = g[["X_OBS", "Y_OBS"]].to_numpy()
        tr = cKDTree(xy)
        nn[g.index] = tr.query_ball_point(xy, 6.0, return_length=True) - 1
        nn10[g.index] = tr.query_ball_point(xy, 10.0, return_length=True) - 1
    gt["N_NEIGH"] = nn
    gt["N_NEIGH10"] = nn10
    gt["LONER"] = at["loner"][gt.CELL_ID].astype(bool)
    if movie is not None:
        xi = np.clip(np.rint(gt.X_OBS).astype(int), 0, S - 1); yi = np.clip(np.rint(gt.Y_OBS).astype(int), 0, S - 1)
        gt["I_OBS"] = movie[gt.FRAME.to_numpy(), yi, xi]
    return gt


def label_frame(gt_frame: pd.DataFrame, size: int, max_filter: int = 5):
    """On-demand label image of which cells cover each pixel of one frame (observed positions):
    a square of half-width max_filter/2 + RADIUS around each cell's observed position.
    Returns (owner, count): owner = CELL_ID of the brightest covering cell (-1 if none),
    count = number of cells covering the pixel."""
    owner = np.full((size, size), -1, np.int64)
    best = np.zeros((size, size), np.float32)
    count = np.zeros((size, size), np.uint16)
    for cid, x, y, r, a in gt_frame[["CELL_ID", "X_OBS", "Y_OBS", "RADIUS", "AMP"]].itertuples(index=False):
        hw = max_filter / 2.0 + r / 2.0
        x0, x1 = int(max(math.ceil(x - hw), 0)), int(min(math.floor(x + hw), size - 1))
        y0, y1 = int(max(math.ceil(y - hw), 0)), int(min(math.floor(y + hw), size - 1))
        if x1 < x0 or y1 < y0:
            continue
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        count[sl] += 1
        m = best[sl] < a
        owner[sl][m] = cid; best[sl][m] = a
    return owner, count


def generate(p: SynthParams, log=print):
    """Simulate + render + ground truth. Returns (movie uint8 (T,S,S), gt DataFrame, sim dict)."""
    sim = simulate(p, log=log)
    movie = render(p, sim, log=log)
    gt = ground_truth(p, sim, movie)
    return movie, gt, sim
