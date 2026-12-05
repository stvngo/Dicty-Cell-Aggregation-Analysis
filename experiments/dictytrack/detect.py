"""Native re-implementation of TrackMate's ThresholdDetector (2D) and variants.

TrackMate (MaskUtils.fromThresholdWithROI) thresholds the frame, labels connected
components, creates one spot per component and stores the component pixel count as
QUALITY. With "simplify contours" it traces the pixel outline polygon, smooths it and
runs Douglas-Peucker; POSITION_X/Y is then the polygon centroid and AREA the polygon
area. The exact choices (>, >=, connectivity, smoothing) are options here so they can be
checked empirically against the trial_5 CSV (QUALITY is an exact integer pixel count).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

STRUCT = {4: ndi.generate_binary_structure(2, 1), 8: ndi.generate_binary_structure(2, 2)}


def components(img: np.ndarray, thr: float, strict: bool = True, connectivity: int = 4):
    mask = img > thr if strict else img >= thr
    lab, n = ndi.label(mask, structure=STRUCT[connectivity])
    return lab, n


# ---------------------------------------------------------------- polygon helpers
def outline_polygon(comp: np.ndarray) -> np.ndarray:
    """Outer pixel-edge outline of one binary component as (N,2) x,y vertices.

    Corner coordinates: pixel (r, c) spans [c, c+1] x [r, r+1] (ImageJ ROI convention).
    Directed boundary edges keep the foreground on one side; they are chained into loops
    and the loop with the largest |area| (the outer boundary) is returned, with collinear
    vertices removed. Holes are ignored (filled), like an ImageJ polygon ROI.
    """
    m = np.pad(comp.astype(bool), 1)
    r, c = np.nonzero(m)
    nxt: dict = {}

    def add(a, b):
        nxt.setdefault(a, []).append(b)

    for rr, cc in zip(r, c):
        x, y = cc - 1, rr - 1  # undo pad in corner coordinates
        if not m[rr - 1, cc]:
            add((x, y), (x + 1, y))
        if not m[rr, cc + 1]:
            add((x + 1, y), (x + 1, y + 1))
        if not m[rr + 1, cc]:
            add((x + 1, y + 1), (x, y + 1))
        if not m[rr, cc - 1]:
            add((x, y + 1), (x, y))
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop, cur, prev_dir = [start], start, None
        while True:
            outs = nxt[cur]
            if len(outs) > 1 and prev_dir is not None:
                # pinch vertex: take the right-hand turn (keeps diagonal pixels apart)
                def turn(o):
                    d = (o[0] - cur[0], o[1] - cur[1])
                    return prev_dir[0] * d[1] - prev_dir[1] * d[0]
                outs.sort(key=turn, reverse=True)
            nx = outs.pop(0)
            if not outs:
                del nxt[cur]
            prev_dir = (nx[0] - cur[0], nx[1] - cur[1])
            cur = nx
            if cur == start:
                break
            loop.append(cur)
        loops.append(np.array(loop, dtype=float))
    p = max(loops, key=lambda q: abs(poly_area_centroid(q)[0]))
    # remove collinear vertices
    d1 = p - np.roll(p, 1, axis=0)
    d2 = np.roll(p, -1, axis=0) - p
    keep = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) > 1e-12
    return p[keep]


def poly_area_centroid(p: np.ndarray):
    x, y = p[:, 0], p[:, 1]
    xs, ys = np.roll(x, -1), np.roll(y, -1)
    cr = x * ys - xs * y
    a = cr.sum() / 2.0
    if abs(a) < 1e-12:
        return 0.0, x.mean(), y.mean()
    cx = ((x + xs) * cr).sum() / (6 * a)
    cy = ((y + ys) * cr).sum() / (6 * a)
    return abs(a), cx, cy


def smooth_polygon(p: np.ndarray, interval: float) -> np.ndarray:
    """Moving average of vertices within +-interval/2 arc length (cyclic)."""
    if interval <= 0 or len(p) < 4:
        return p
    seg = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)[:-1]])
    L = seg.sum()
    out = np.empty_like(p)
    for i in range(len(p)):
        d = np.abs(s - s[i]); d = np.minimum(d, L - d)
        w = d <= interval / 2
        out[i] = p[w].mean(axis=0)
    return out


def douglas_peucker(p: np.ndarray, eps: float) -> np.ndarray:
    if eps <= 0 or len(p) < 4:
        return p
    import cv2
    q = cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), eps, True)[:, 0, :].astype(float)
    return q if len(q) >= 3 else p


# ---------------------------------------------------------------- detector
def detect_frame(img: np.ndarray, frame: int, thr: float = 99, strict: bool = True, connectivity: int = 4,
                 centroid: str = "pixel", smooth: float = 0.0, dp_eps: float = 0.0, offset: float = 0.0,
                 min_pixels: int = 1) -> pd.DataFrame:
    """Spots of one frame. centroid: 'pixel' (mean of pixel centres) or 'polygon'.
    `offset` is added to x,y (TrackMate/ImageJ pixel-centre convention check)."""
    lab, n = components(img, thr, strict, connectivity)
    if n == 0:
        return pd.DataFrame(columns=["FRAME", "POSITION_X", "POSITION_Y", "QUALITY", "AREA"])
    idx = np.arange(1, n + 1)
    cnt = ndi.sum_labels(np.ones_like(lab), lab, idx)
    keep = cnt >= min_pixels
    rows = []
    if centroid == "pixel":
        cy, cx = np.array(ndi.center_of_mass(np.ones_like(lab), lab, idx)).T
        mean_i = ndi.mean(img, lab, idx)
        df = pd.DataFrame({"FRAME": frame, "POSITION_X": cx + offset, "POSITION_Y": cy + offset,
                           "QUALITY": cnt, "AREA": cnt, "MEAN_INTENSITY": mean_i})
        return df[keep].reset_index(drop=True)
    objs = ndi.find_objects(lab)
    for k, sl in enumerate(objs, start=1):
        if not keep[k - 1]:
            continue
        comp = lab[sl] == k
        p = outline_polygon(comp)
        p = smooth_polygon(p, smooth)
        p = douglas_peucker(p, dp_eps)
        a, x, y = poly_area_centroid(p)
        rows.append((frame, x + sl[1].start + offset, y + sl[0].start + offset, cnt[k - 1], a))
    return pd.DataFrame(rows, columns=["FRAME", "POSITION_X", "POSITION_Y", "QUALITY", "AREA"])


def detect_movie(movie: np.ndarray, frames, n_jobs: int = 16, **kw) -> pd.DataFrame:
    """Run detect_frame over frames (movie index == output FRAME unless `frame_map` given)."""
    from joblib import Parallel, delayed
    frame_map = kw.pop("frame_map", None)
    frames = list(frames)
    out = Parallel(n_jobs=n_jobs, batch_size=16)(
        delayed(detect_frame)(np.asarray(movie[f]), frame_map(f) if frame_map else f, **kw) for f in frames)
    df = pd.concat(out, ignore_index=True)
    df.insert(0, "ID", np.arange(len(df), dtype=np.int64))
    return df
