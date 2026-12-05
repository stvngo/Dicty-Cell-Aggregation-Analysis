"""Screenshots for side-by-side comparison of segmentations and links."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REF_C = "#00e5ff"   # cyan  = TrackMate reference
PRED_C = "#ff2bd6"  # magenta = our tracker


def _edges_xy(spots: pd.DataFrame, edges: pd.DataFrame, frame: int) -> np.ndarray:
    """Segments (x0,y0,x1,y1) of edges whose source is in `frame`."""
    s = spots.set_index("ID")
    e = edges[edges.SPOT_SOURCE_ID.isin(s.index[s.FRAME == frame])]
    e = e[e.SPOT_TARGET_ID.isin(s.index)]
    a = s.loc[e.SPOT_SOURCE_ID, ["POSITION_X", "POSITION_Y"]].to_numpy()
    b = s.loc[e.SPOT_TARGET_ID, ["POSITION_X", "POSITION_Y"]].to_numpy()
    return np.hstack([a, b]) if len(a) else np.zeros((0, 4))


def compare_panel(img: np.ndarray, frame: int, ref, pred=None, center=None, half: int = 48, ax=None,
                  title: str | None = None, show_links: bool = True):
    """Draw one frame crop with reference (cyan circles) and prediction (magenta +)."""
    H, W = img.shape
    cx, cy = center if center is not None else (W // 2, H // 2)
    x0, x1 = int(max(cx - half, 0)), int(min(cx + half, W))
    y0, y1 = int(max(cy - half, 0)), int(min(cy + half, H))
    ax = ax or plt.gca()
    ax.imshow(img[y0:y1, x0:x1], cmap="gray", extent=(x0 - .5, x1 - .5, y1 - .5, y0 - .5),
              interpolation="nearest")
    for tr, c, mk, ms in [(ref, REF_C, "o", 9), (pred, PRED_C, "+", 9)]:
        if tr is None:
            continue
        sp = tr.spots
        f = sp[(sp.FRAME == frame) & sp.POSITION_X.between(x0, x1) & sp.POSITION_Y.between(y0, y1)]
        ax.plot(f.POSITION_X, f.POSITION_Y, mk, mfc="none", mec=c, ms=ms, mew=1.2)
        if show_links:
            for x_a, y_a, x_b, y_b in _edges_xy(sp, tr.edges, frame):
                if x0 <= x_a <= x1 and y0 <= y_a <= y1:
                    ax.annotate("", (x_b, y_b), (x_a, y_a),
                                arrowprops=dict(arrowstyle="->", color=c, lw=1.0, shrinkA=0, shrinkB=0))
    ax.set_xlim(x0 - .5, x1 - .5); ax.set_ylim(y1 - .5, y0 - .5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title or f"frame {frame}", fontsize=8)
    return ax


def strip(movie: np.ndarray, frames, ref, pred, center, half=40, path: Path | None = None, suptitle=""):
    """A row of panels over consecutive frames. Arrows: links leaving that frame."""
    frames = list(frames)
    fig, axs = plt.subplots(1, len(frames), figsize=(2.6 * len(frames), 2.9), dpi=110)
    for ax, f in zip(np.atleast_1d(axs), frames):
        compare_panel(np.asarray(movie[f]), f, ref, pred, center, half, ax=ax)
    fig.suptitle(suptitle + "   cyan o = TrackMate, magenta + = ours", fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path); plt.close(fig)
    return fig


def full_frame(movie, frame, ref, pred, path: Path, title=""):
    img = np.asarray(movie[frame])
    fig, ax = plt.subplots(figsize=(9, 9), dpi=110)
    compare_panel(img, frame, ref, pred, center=(img.shape[1] / 2, img.shape[0] / 2),
                  half=max(img.shape) // 2, ax=ax, title=title or f"frame {frame}", show_links=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
