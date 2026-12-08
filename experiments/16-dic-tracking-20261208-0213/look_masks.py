"""Visual tuning of the exclusion masks (exp 16): for early / middle / late frames show the DIC frame, a 'bright
highlight' map (pixels brighter than the local background: DIC relief of the growing organism / crystals, which cells
rarely produce) and the normalised whole-movie mean (static dark structures such as the dish edge)."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dictytrack.io import load_movie
from dictytrack.run import run_dir
out = run_dir(HERE, "look_masks")
for m in ["5_1_dic", "5_2_dic", "31_2_dic"]:
    mv = load_movie(m); T = mv.shape[0]
    fr = np.linspace(0, T - 1, 60).astype(int)
    mean = np.mean([np.asarray(mv[f]).astype(np.float32) / np.median(mv[f]) for f in fr], axis=0)
    fig, ax = plt.subplots(3, 4, figsize=(17, 13), dpi=80)
    for i, f in enumerate([int(.1 * T), int(.5 * T), int(.95 * T)]):
        img = np.asarray(mv[f]).astype(np.float32); sm = ndi.gaussian_filter(img, 1.0)
        bg = ndi.zoom(ndi.percentile_filter(sm[::4, ::4], 80, size=16), 4, order=1)
        sig = 1.4826 * np.median(np.abs(sm - bg))
        bright = ndi.gaussian_filter((sm - bg) / sig, 2.0)
        dark = ndi.gaussian_filter((bg - sm) / sig, 2.0)
        ax[i, 0].imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5)); ax[i, 0].set_title(f"{m} frame {f}", fontsize=9)
        ax[i, 1].imshow(bright, cmap="magma", vmin=0, vmax=4); ax[i, 1].set_title("brighter than local background (noise units)", fontsize=9)
        ax[i, 2].imshow(dark, cmap="magma", vmin=0, vmax=4); ax[i, 2].set_title("darker than local background", fontsize=9)
        ax[i, 3].imshow(mean, cmap="gray", vmin=0.3, vmax=1.3); ax[i, 3].contour(ndi.gaussian_filter(mean, 6), levels=[0.6, 0.7, 0.8], colors=["r", "orange", "y"], linewidths=.8)
        ax[i, 3].set_title("whole-movie normalised mean; contours 0.6 / 0.7 / 0.8", fontsize=9)
    for x in ax.ravel(): x.set_xticks([0, 256, 511]); x.set_yticks([0, 256, 511]); x.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(out / f"masks_{m}.png"); plt.close(fig)
print(out)
