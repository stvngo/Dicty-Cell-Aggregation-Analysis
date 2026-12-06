"""Render a review MP4: every movie frame with the tracks drawn on top, accumulating, so that the
last frame shows every trajectory in full.

usage: render_video.py MOVIE SPOTS EDGES OUT.mp4 --title "..." [--reversed] [--scale 2] [--fps 60]
  SPOTS/EDGES: parquet (or csv) with ID, FRAME, POSITION_X, POSITION_Y / SPOT_SOURCE_ID, SPOT_TARGET_ID.
  --reversed: the tracking used TrackMate's time-reversed frame numbering (FRAME f = movie frame T-1-f).
Drawing: each link is drawn once, onto a persistent trail layer, at the (forward-time) frame where it
ends; the trail layer is alpha-blended over the frame. Dots = spots that belong to a track, in the
current frame. One colour per track (connected component of the link graph).
--fade N: trails fade to 5% opacity N frames after being drawn (a moving "recent history" view).
"""
import argparse, sys, time
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.io import load_movie


def read(p):
    p = Path(p)
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("movie"); ap.add_argument("spots"); ap.add_argument("edges"); ap.add_argument("out")
    ap.add_argument("--title", default=""); ap.add_argument("--reversed", action="store_true")
    ap.add_argument("--scale", type=int, default=2); ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--alpha", type=float, default=0.75)
    ap.add_argument("--fade", type=int, default=0,
                    help="if > 0, trails decay to 5%% opacity this many frames after being drawn (0 = never fade)")
    a = ap.parse_args()
    t0 = time.time()
    mov = load_movie(a.movie); T, H, W = mov.shape
    sp = read(a.spots)[["ID", "FRAME", "POSITION_X", "POSITION_Y"]].copy()
    ed = read(a.edges)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]
    if a.reversed:
        sp["FRAME"] = T - 1 - sp.FRAME
    linked = pd.Index(ed.SPOT_SOURCE_ID).union(pd.Index(ed.SPOT_TARGET_ID))
    sp = sp[sp.ID.isin(linked)].reset_index(drop=True)
    idx = pd.Index(sp.ID)
    si, ti = idx.get_indexer(ed.SPOT_SOURCE_ID), idx.get_indexer(ed.SPOT_TARGET_ID)
    ok = (si >= 0) & (ti >= 0); si, ti = si[ok], ti[ok]
    n = len(sp)
    _, comp = connected_components(coo_matrix((np.ones(len(si)), (si, ti)), shape=(n, n)), directed=False)
    rng = np.random.default_rng(1)
    hues = rng.integers(0, 180, comp.max() + 1).astype(np.uint8)
    hsv = np.stack([hues, np.full_like(hues, 230), np.full_like(hues, 255)], 1)[None]
    pal = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0].astype(np.uint8)          # track colour table (RGB)
    col = pal[comp]                                                          # per-spot colour
    s = a.scale
    X = (sp.POSITION_X.to_numpy() + 0.5) * s; Y = (sp.POSITION_Y.to_numpy() + 0.5) * s
    F = sp.FRAME.to_numpy()
    fend = np.maximum(F[si], F[ti])
    order = np.argsort(fend, kind="stable"); si, ti, fend = si[order], ti[order], fend[order]
    ebounds = np.searchsorted(fend, np.arange(T + 1))
    sorder = np.argsort(F, kind="stable"); sbounds = np.searchsorted(F[sorder], np.arange(T + 1))
    trail = np.zeros((H * s, W * s, 3), np.uint8); mask = np.zeros((H * s, W * s), np.uint8)
    SH = 4  # cv2 sub-pixel shift bits
    w = imageio.get_writer(a.out, fps=a.fps, codec="libx264", quality=7, pixelformat="yuv420p",
                           macro_block_size=16, ffmpeg_log_level="error")
    fade = a.fade > 0
    if fade:  # float layers that decay every frame; new links are drawn on fresh uint8 layers and composited
        decay = 0.05 ** (1.0 / a.fade)
        trail_f = np.zeros((H * s, W * s, 3), np.float32); mask_f = np.zeros((H * s, W * s), np.float32)
    for f in range(T):
        if fade:
            trail[:] = 0; mask[:] = 0
        for k in range(ebounds[f], ebounds[f + 1]):
            i, j = si[k], ti[k]
            p0 = (int(X[i] * (1 << SH)), int(Y[i] * (1 << SH))); p1 = (int(X[j] * (1 << SH)), int(Y[j] * (1 << SH)))
            c = tuple(int(v) for v in col[i])
            cv2.line(trail, p0, p1, c, 1, cv2.LINE_AA, SH); cv2.line(mask, p0, p1, 255, 1, cv2.LINE_AA, SH)
        if fade:
            nm = mask.astype(np.float32) / 255.0
            mask_f *= decay
            np.maximum(mask_f, nm, out=mask_f)
            nm3 = nm[:, :, None]
            trail_f[:] = trail_f * (1 - nm3) + trail.astype(np.float32) * nm3
        g = np.asarray(mov[f])
        if g.dtype != np.uint8:
            lo, hi = np.percentile(g, [1, 99.7]); g = np.clip((g - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
        img = cv2.resize(g, (W * s, H * s), interpolation=cv2.INTER_NEAREST)
        img = np.repeat(img[:, :, None], 3, 2).astype(np.float32)
        if fade:
            m = (mask_f * a.alpha)[:, :, None]
            out = (img * (1 - m) + trail_f * m).astype(np.uint8)
        else:
            m = (mask.astype(np.float32) / 255.0 * a.alpha)[:, :, None]
            out = (img * (1 - m) + trail.astype(np.float32) * m).astype(np.uint8)
        for k in sorder[sbounds[f]:sbounds[f + 1]]:
            cv2.circle(out, (int(X[k] * (1 << SH)), int(Y[k] * (1 << SH))), 2 << SH, tuple(int(v) for v in col[k]), -1, cv2.LINE_AA, SH)
        cv2.rectangle(out, (0, 0), (W * s, 30), (0, 0, 0), -1)
        cv2.putText(out, f"{a.title}   frame {f}/{T - 1}   t = {f * 15 / 60:.1f} min", (8, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        w.append_data(out)
    w.close()
    print(f"{a.out}: {T} frames, {n} spots, {len(si)} links, {comp.max() + 1} tracks, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
