"""Review video of a two-level run: cluster contours (one colour per cluster lineage, ID label), cell tracks
with fading trails, and JOIN (white ring) / LEAVE (yellow ring) events shown for 20 frames.

usage: render_two_level.py MOVIE RUN_DIR OUT.mp4 [--fade 300] [--title ...]
(Adapted from exp 09's render_video.py; that file is not modified.)
"""
import argparse, sys, time
from pathlib import Path
import cv2, imageio.v2 as imageio, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.io import load_movie

SH = 4


def pal(i):
    h = np.uint8((int(i) * 47) % 180)
    return tuple(int(v) for v in cv2.cvtColor(np.array([[[h, 230, 255]]], np.uint8), cv2.COLOR_HSV2RGB)[0, 0])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("movie"); ap.add_argument("run"); ap.add_argument("out")
    ap.add_argument("--fade", type=int, default=300); ap.add_argument("--title", default=""); ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--fps", type=int, default=60)
    a = ap.parse_args(); t0 = time.time(); R = Path(a.run); s = a.scale
    mov = load_movie(a.movie); T, H, W = mov.shape
    cells = pd.read_parquet(R / "cells.parquet"); ce = pd.read_parquet(R / "cell_edges.parquet")
    cl = pd.read_parquet(R / "clusters.parquet"); ev = pd.read_parquet(R / "events.parquet")
    pos = cells.set_index("ID")
    X = (pos.POSITION_X + .5) * s; Y = (pos.POSITION_Y + .5) * s; F = pos.FRAME; TR = pos.CELL_TRACK_ID
    xs, ys = X.reindex(ce.SPOT_SOURCE_ID).to_numpy(), Y.reindex(ce.SPOT_SOURCE_ID).to_numpy()
    xt, yt = X.reindex(ce.SPOT_TARGET_ID).to_numpy(), Y.reindex(ce.SPOT_TARGET_ID).to_numpy()
    fe = np.maximum(F.reindex(ce.SPOT_SOURCE_ID).to_numpy(), F.reindex(ce.SPOT_TARGET_ID).to_numpy())
    trk = TR.reindex(ce.SPOT_SOURCE_ID).to_numpy()
    o = np.argsort(fe, kind="stable"); xs, ys, xt, yt, fe, trk = xs[o], ys[o], xt[o], yt[o], fe[o], trk[o]
    eb = np.searchsorted(fe, np.arange(T + 1))
    linked = pd.Index(ce.SPOT_SOURCE_ID).union(pd.Index(ce.SPOT_TARGET_ID))
    cur = pos.loc[pos.index.isin(linked)]
    curg = {f: g for f, g in cur.groupby("FRAME")}
    clg = {f: g for f, g in cl.groupby("FRAME")}
    rings = []
    for kind, colr in [("JOIN", (255, 255, 255)), ("LEAVE", (255, 220, 0))]:
        e = ev[ev.EVENT == kind]
        p = pos.reindex(e.CELL_SPOT_ID)
        rings += [(int(f), float(x), float(y), colr) for f, x, y in zip(e.FRAME, (p.POSITION_X + .5) * s, (p.POSITION_Y + .5) * s)]
    rings = pd.DataFrame(rings, columns=["f", "x", "y", "c"]).sort_values("f")
    decay = 0.05 ** (1.0 / a.fade) if a.fade > 0 else 1.0
    trail = np.zeros((H * s, W * s, 3), np.float32); mask = np.zeros((H * s, W * s), np.float32)
    lay = np.zeros((H * s, W * s, 3), np.uint8); lm = np.zeros((H * s, W * s), np.uint8)
    w = imageio.get_writer(a.out, fps=a.fps, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=16,
                           ffmpeg_log_level="error")
    for f in range(T):
        lay[:] = 0; lm[:] = 0
        for k in range(eb[f], eb[f + 1]):
            p0 = (int(xs[k] * 16), int(ys[k] * 16)); p1 = (int(xt[k] * 16), int(yt[k] * 16)); c = pal(trk[k])
            cv2.line(lay, p0, p1, c, 1, cv2.LINE_AA, SH); cv2.line(lm, p0, p1, 255, 1, cv2.LINE_AA, SH)
        nm = lm.astype(np.float32) / 255.0
        mask *= decay; np.maximum(mask, nm, out=mask)
        trail[:] = trail * (1 - nm[:, :, None]) + lay.astype(np.float32) * nm[:, :, None]
        g = cv2.resize(np.asarray(mov[f]), (W * s, H * s), interpolation=cv2.INTER_NEAREST)
        img = np.repeat(g[:, :, None], 3, 2).astype(np.float32)
        m = (mask * 0.75)[:, :, None]
        out = (img * (1 - m) + trail * m).astype(np.uint8)
        for _, r in clg.get(f, pd.DataFrame()).iterrows():
            if len(r.POLY_X) >= 3:
                pts = np.stack([(np.asarray(r.POLY_X) + .5) * s * 16, (np.asarray(r.POLY_Y) + .5) * s * 16], 1).astype(np.int32)
                cv2.polylines(out, [pts], True, pal(1000 + r.CLUSTER_ID), 2, cv2.LINE_AA, SH)
                cv2.putText(out, f"C{r.CLUSTER_ID}", (int((r.POSITION_X + .5) * s) - 10, int((r.POSITION_Y + .5) * s) + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        for _, r in curg.get(f, pd.DataFrame()).iterrows():
            cv2.circle(out, (int((r.POSITION_X + .5) * s * 16), int((r.POSITION_Y + .5) * s * 16)), 2 << SH, pal(r.CELL_TRACK_ID), -1, cv2.LINE_AA, SH)
        rr = rings[(rings.f > f - 20) & (rings.f <= f)]
        for x, y, c in zip(rr.x, rr.y, rr.c):
            cv2.circle(out, (int(x * 16), int(y * 16)), 7 << SH, c, 1, cv2.LINE_AA, SH)
        cv2.rectangle(out, (0, 0), (W * s, 30), (0, 0, 0), -1)
        cv2.putText(out, f"{a.title}  frame {f}/{T-1}  t = {f*15/60:.1f} min   white ring = JOIN, yellow = LEAVE",
                    (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        w.append_data(out)
    w.close(); print(f"{a.out}: {T} frames, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
