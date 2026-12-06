"""Side-by-side crops of candidate detectors on real timeconvol frames (forward time)."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.io import load_movie
from dictytrack import detectors as D
from dictytrack.run import run_dir

EXP = Path(__file__).resolve().parent
out = run_dir(EXP, "look")
mov = load_movie("timeconvol")
cfgs = [("thr99", lambda im: D.threshold_components(im, 0, 99)),
        ("thr60", lambda im: D.threshold_components(im, 0, 60, 8)),
        ("LoG r3 q3", lambda im: D.log_blobs(im, 0, 3.0, 3.0, 40)),
        ("watershed t60", lambda im: D.threshold_watershed(im, 0, 60, 1.5, 4, 8))]
for mf, (cx, cy) in [(100, (256, 256)), (900, (300, 250)), (1500, (250, 300)), (2500, (300, 300))]:
    im = np.asarray(mov[mf])
    fig, axs = plt.subplots(1, len(cfgs) + 1, figsize=(3.2 * (len(cfgs) + 1), 3.6), dpi=110)
    h = 64; sl = (slice(cy - h, cy + h), slice(cx - h, cx + h))
    for ax in axs:
        ax.imshow(im[sl], cmap="gray", extent=(cx - h - .5, cx + h - .5, cy + h - .5, cy - h - .5), vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
    axs[0].set_title(f"movie frame {mf}", fontsize=8)
    for ax, (name, fn) in zip(axs[1:], cfgs):
        d = fn(im); d = d[d.POSITION_X.between(cx - h, cx + h) & d.POSITION_Y.between(cy - h, cy + h)]
        ax.plot(d.POSITION_X, d.POSITION_Y, "+", color="#ff2bd6", ms=6, mew=1.2)
        ax.set_title(f"{name}: {len(d)}", fontsize=8)
    fig.tight_layout(); fig.savefig(out / f"crop_mf{mf}.png"); plt.close(fig)
print(out)
