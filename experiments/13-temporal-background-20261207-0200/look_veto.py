"""Visual check of the temporal veto: exp 11 combined-rule spots kept (Gt >= 1, green) vs vetoed (red), over the
time-convolved fluorescence (left) and the DIC image (right) of the same frame."""
import glob, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dictytrack.io import load_movie
from dictytrack.run import run_dir
R = sorted(glob.glob(str(HERE / "runs/*-veto_estimate")))[-1]
out = run_dir(HERE, "look_veto")
for m, bf, f in [("5_2_timeconvol", "5_2_dic", 3525), ("5_2_timeconvol", "5_2_dic", 2725), ("31_2_timeconvol", "31_2_dic", 2475), ("timeconvol", "c1", 525)]:
    s = pd.read_parquet(f"{R}/{m}_scores_with_Gt.parquet")
    frames = np.sort(s.FRAME.unique()); f = int(frames[np.argmin(np.abs(frames - f))])
    w = s[s.FRAME == f]; F = np.asarray(load_movie(m)[f]); B = np.asarray(load_movie(bf)[f]).astype(float)
    cx = cy = 256; h = 96
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.6), dpi=110)
    axs[0].imshow(F, cmap="gray", vmin=0, vmax=255); lo, hi = np.percentile(B, [1, 99]); axs[1].imshow(B, cmap="gray", vmin=lo, vmax=hi)
    for ax in axs:
        k = w[w.GT >= 1]; v = w[w.GT < 1]
        ax.plot(k.POSITION_X, k.POSITION_Y, "o", mfc="none", mec="#22cc55", ms=5, mew=1.1, label=f"kept (temporal contrast >= 1): {len(k)}")
        ax.plot(v.POSITION_X, v.POSITION_Y, "x", color="#ff3344", ms=4, mew=1.1, label=f"vetoed: {len(v)}")
        ax.set_xlim(cx - h, cx + h); ax.set_ylim(cy + h, cy - h); ax.set_xticks([]); ax.set_yticks([])
    axs[0].set_title(f"{m} frame {f} (fluorescence)", fontsize=9); axs[1].set_title(f"{bf} frame {f} (brightfield)", fontsize=9)
    axs[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(out / f"veto_{m}_f{f}.png"); plt.close(fig)
print(out)
