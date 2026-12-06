"""Raw vs time-convolved frames (5_1, and the original movie's c1) for the same frame/crop."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.io import load_movie
from dictytrack.run import run_dir
out = run_dir(Path(__file__).resolve().parent, "raw_vs_conv")
pairs = [("5_1", "5_1_timeconvol", [300, 2000]), ("c1", "timeconvol", [300, 1500])]
for raw, conv, frames in pairs:
    R, C = load_movie(raw), load_movie(conv)
    fig, axs = plt.subplots(len(frames), 3, figsize=(10, 3.4 * len(frames)), dpi=110)
    for row, f in zip(axs, frames):
        r = np.asarray(R[f]).astype(float); c = np.asarray(C[f]).astype(float)
        sl = (slice(160, 320), slice(160, 320))
        lo, hi = np.percentile(r, [1, 99.5])
        row[0].imshow(r[sl], cmap="gray", vmin=lo, vmax=hi); row[0].set_title(f"{raw} raw f{f} ({R.dtype})", fontsize=8)
        row[1].imshow(c[sl], cmap="gray", vmin=0, vmax=255); row[1].set_title(f"{conv} f{f}", fontsize=8)
        r2 = np.asarray(R[min(f + 4, R.shape[0] - 1)]).astype(float)
        row[2].imshow((r2 - r)[sl], cmap="RdBu_r", vmin=-(hi - lo) / 3, vmax=(hi - lo) / 3); row[2].set_title(f"raw f{f+4} - f{f} (motion)", fontsize=8)
        for ax in row: ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(out / f"{raw}.png"); plt.close(fig)
print(out)
