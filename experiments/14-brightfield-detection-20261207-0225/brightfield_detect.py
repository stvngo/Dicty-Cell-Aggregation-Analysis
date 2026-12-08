"""Cell detection in the brightfield channels (DIC for 5_1 / 5_2 / 31_2, c1 for Capture 4) -- experiment 14.

Problem tackled (open direction 2, 2026-12-07): every tracker so far detects on the TIME-CONVOLVED fluorescence
(5x5 max + 51-frame box, exp 03), so positions are ~13-minute averages and speeds / MSD are low-pass filtered; the
fluorescence background also carries texture and drift (exp 11/13). The brightfield images are instantaneous, sharp,
free of the fluorescence background, and registered to the fluorescence (exp 12: correlation peaks at zero shift).
Cells there are DARK objects on a bright field.

Detector: darkness map d = (local bright-field background - Gaussian-smoothed image) / brightfield noise, with the
background = 80th percentile in a ~64 px window (block-averaged, smoothed back) and the noise = lower-tail spread of d;
optional temporal averaging over +-`t_avg` frames (noise reduction while keeping kinematics); cells = LoG peaks of d at
radius `radius` with LoG response >= k_snr x LoG noise and darkness >= k_dark.
"""
from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "11-background-relative-detection-20261207-0018"))
from relative_detect import lower_tail_sigma  # noqa: E402


@dataclass
class BFParams:
    radius: float = 4.0       # px; cells look larger in brightfield than in the max-filtered fluorescence? tuned below
    smooth: float = 1.0
    bg_block: int = 4
    bg_window: int = 16
    bg_percentile: float = 80.0
    k_snr: float = 3.0
    k_dark: float = 2.0
    t_avg: int = 1            # average brightfield frames t-t_avg..t+t_avg before detecting (1 = 3 frames, 45 s)
    radii: tuple = ()         # if set: multi-scale detection over these radii (scale-normalised LoG in noise units,
                              # peaks in space AND scale); cell size differs between movies (5_1 ~2 px, 31_2 ~3 px)

    def to_dict(self):
        return asdict(self)


def darkness(img: np.ndarray, p: BFParams) -> np.ndarray:
    f = ndi.gaussian_filter(img.astype(np.float32), p.smooth)
    H, W = f.shape; b = p.bg_block
    small = f[: H // b * b, : W // b * b].reshape(H // b, b, W // b, b).mean(axis=(1, 3))
    hi = ndi.percentile_filter(small, p.bg_percentile, size=p.bg_window, mode="reflect")
    hi = ndi.gaussian_filter(hi, p.bg_window / 4)
    Bg = ndi.zoom(hi, (H / hi.shape[0], W / hi.shape[1]), order=1)[:H, :W]
    d = Bg - f
    return d / lower_tail_sigma(d, 1e-3)


def detect_frame(stack: np.ndarray, frame: int, p: BFParams) -> pd.DataFrame:
    """stack: brightfield frames t-t_avg..t+t_avg (already sliced)."""
    d = darkness(np.mean(stack.astype(np.float32), axis=0), p)
    s = p.radius / math.sqrt(2)
    L = -ndi.gaussian_laplace(d, s) * s * s
    sigL = lower_tail_sigma(L, 1e-3)
    G = ndi.gaussian_filter(d, s)
    pk = (L == ndi.maximum_filter(L, size=3)) & (L >= p.k_snr * sigL) & (G >= p.k_dark)
    ys, xs = np.nonzero(pk)
    H, W = L.shape
    dx = np.zeros(len(xs)); dy = np.zeros(len(xs))
    ok = (xs > 0) & (xs < W - 1) & (ys > 0) & (ys < H - 1)
    x, y = xs[ok], ys[ok]
    gx = (L[y, x + 1] - L[y, x - 1]) / 2; gxx = L[y, x + 1] - 2 * L[y, x] + L[y, x - 1]
    gy = (L[y + 1, x] - L[y - 1, x]) / 2; gyy = L[y + 1, x] - 2 * L[y, x] + L[y - 1, x]
    dx[ok] = np.clip(-gx / np.where(gxx == 0, -1, gxx), -0.5, 0.5)
    dy[ok] = np.clip(-gy / np.where(gyy == 0, -1, gyy), -0.5, 0.5)
    return pd.DataFrame({"FRAME": frame, "POSITION_X": xs + dx, "POSITION_Y": ys + dy, "QUALITY": L[ys, xs],
                         "SNR": L[ys, xs] / sigL, "DARK": G[ys, xs], "RADIUS": p.radius, "AREA": np.pi * p.radius ** 2})


def detect_frame_multiscale(stack: np.ndarray, frame: int, p: BFParams) -> pd.DataFrame:
    d = darkness(np.mean(stack.astype(np.float32), axis=0), p)
    S, Gs = [], []
    for r in p.radii:
        s = r / math.sqrt(2)
        L = -ndi.gaussian_laplace(d, s) * s * s
        S.append(L / lower_tail_sigma(L, 1e-3)); Gs.append(ndi.gaussian_filter(d, s))
    S = np.stack(S); Gs = np.stack(Gs)
    mx = ndi.maximum_filter(S, size=(3, 3, 3), mode="nearest")
    pk = (S == mx) & (S >= p.k_snr) & (Gs >= p.k_dark)
    ks, ys, xs = np.nonzero(pk)
    # sub-pixel refinement (quadratic fit on the peak's own scale). A first version returned integer positions, which
    # made every 5-frame DIC speed a multiple of 1 px (median exactly 2.985 um/min) -- superseded.
    H, W = S.shape[1:]
    dx = np.zeros(len(xs)); dy = np.zeros(len(xs))
    ok = (xs > 0) & (xs < W - 1) & (ys > 0) & (ys < H - 1)
    k_, y_, x_ = ks[ok], ys[ok], xs[ok]
    gx = (S[k_, y_, x_ + 1] - S[k_, y_, x_ - 1]) / 2; gxx = S[k_, y_, x_ + 1] - 2 * S[k_, y_, x_] + S[k_, y_, x_ - 1]
    gy = (S[k_, y_ + 1, x_] - S[k_, y_ - 1, x_]) / 2; gyy = S[k_, y_ + 1, x_] - 2 * S[k_, y_, x_] + S[k_, y_ - 1, x_]
    dx[ok] = np.clip(-gx / np.where(gxx == 0, -1, gxx), -0.5, 0.5)
    dy[ok] = np.clip(-gy / np.where(gyy == 0, -1, gyy), -0.5, 0.5)
    # one peak per location: keep the strongest scale within 2 px
    df = pd.DataFrame({"FRAME": frame, "POSITION_X": xs + dx, "POSITION_Y": ys + dy, "SNR": S[ks, ys, xs],
                       "DARK": Gs[ks, ys, xs], "RADIUS": np.asarray(p.radii, float)[ks]}).sort_values("SNR", ascending=False)
    if len(df):
        from scipy.spatial import cKDTree
        xy = df[["POSITION_X", "POSITION_Y"]].to_numpy(); keep = np.ones(len(df), bool)
        for i, nb in enumerate(cKDTree(xy).query_ball_point(xy, r=2.0)):
            if keep[i]:
                for j in nb:
                    if j > i: keep[j] = False
        df = df[keep]
    df["QUALITY"] = df.SNR; df["AREA"] = np.pi * df.RADIUS ** 2
    return df.reset_index(drop=True)


def _worker(args):
    name, frames, p = args
    from dictytrack.io import load_movie
    mv = load_movie(name); T = mv.shape[0]
    out = []
    for f in frames:
        lo, hi = max(0, f - p.t_avg), min(T, f + p.t_avg + 1)
        out.append((detect_frame_multiscale if p.radii else detect_frame)(np.asarray(mv[lo:hi]), f, p))
    return pd.concat(out, ignore_index=True)


def detect_movie(name: str, p: BFParams, frames=None, n_jobs: int = 12) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    from dictytrack.io import load_movie
    T = load_movie(name).shape[0]
    frames = list(range(T)) if frames is None else list(frames)
    chunks = [frames[i::n_jobs] for i in range(n_jobs)]
    with ProcessPoolExecutor(n_jobs) as ex:
        dfs = list(ex.map(_worker, [(name, c, p) for c in chunks]))
    df = pd.concat(dfs, ignore_index=True).sort_values("FRAME").reset_index(drop=True)
    df.insert(0, "ID", np.arange(len(df), dtype=np.int64))
    return df
