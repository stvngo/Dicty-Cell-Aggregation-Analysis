"""Zoomed DIC frames with a 32 px grid, to place the exclusion masks by eye (exp 16)."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dictytrack.io import load_movie
from dictytrack.run import run_dir
out = run_dir(HERE, "look_grid")
for m, fracs in [("31_2_dic", [0.02, 0.35, 0.65, 0.99]), ("5_1_dic", [0.02, 0.99]), ("5_2_dic", [0.02, 0.99])]:
    mv = load_movie(m); T = mv.shape[0]
    fig, ax = plt.subplots(1, len(fracs), figsize=(6.5 * len(fracs), 6.8), dpi=90)
    for a, fr in zip(ax, fracs):
        f = int(fr * (T - 1)); img = np.asarray(mv[f]).astype(float)
        a.imshow(img, cmap="gray", vmin=np.percentile(img, .5), vmax=np.percentile(img, 99.5))
        for g in range(0, 512, 32):
            a.axhline(g, color="c", lw=.3); a.axvline(g, color="c", lw=.3)
        a.set_xticks(range(0, 512, 64)); a.set_yticks(range(0, 512, 64)); a.tick_params(labelsize=7); a.set_title(f"{m} frame {f}", fontsize=10)
    fig.tight_layout(); fig.savefig(out / f"grid_{m}.png"); plt.close(fig)
print(out)
