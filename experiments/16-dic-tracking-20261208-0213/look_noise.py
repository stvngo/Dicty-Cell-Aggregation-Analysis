"""Recall check of the DIC cell detector in crowded frames (exp 16): exp 14's spatial noise unit vs a temporal noise
unit (frame t+1 minus frame t-1) vs a looser spatial cutoff, on dense, streaming and sparse/textured crops."""
import sys
from dataclasses import replace
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from dic_track import DICParams, detect_cells
from dictytrack.io import load_movie
from dictytrack.run import run_dir
out = run_dir(HERE, "look_noise")
V = [("spatial (exp 14)", DICParams(noise="spatial")), ("temporal, no floor", DICParams(noise="temporal", rel_dark_min=0.0)),
     ("combined, floor 0.06", DICParams(noise="combined", rel_dark_min=0.06)), ("combined, floor 0.08", DICParams(noise="combined", rel_dark_min=0.08))]
cases = [("5_2_dic", 400), ("5_2_dic", 1900), ("5_2_dic", 3600), ("5_1_dic", 400), ("31_2_dic", 300), ("31_2_dic", 2850)]
fig, ax = plt.subplots(len(cases), len(V), figsize=(4.6 * len(V), 4.7 * len(cases)), dpi=85)
h = 64; cx = cy = 256
for i, (m, f) in enumerate(cases):
    st = np.asarray(load_movie(m)[f - 1:f + 2]); img = st[1].astype(float); c = img[cy - h:cy + h, cx - h:cx + h]
    for j, (name, p) in enumerate(V):
        d = detect_cells(st, f, p); w = d[d.POSITION_X.between(cx - h, cx + h) & d.POSITION_Y.between(cy - h, cy + h)]
        a = ax[i, j]; a.imshow(img, cmap="gray", vmin=np.percentile(c, .5), vmax=np.percentile(c, 99.5))
        a.plot(w.POSITION_X, w.POSITION_Y, "+", color="#ff2bd6", ms=6, mew=1.1)
        a.set_xlim(cx - h, cx + h); a.set_ylim(cy + h, cy - h); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{m} f{f} | {name}: {len(d)} (crop {len(w)})", fontsize=7)
fig.tight_layout(); fig.savefig(out / "noise_variants.png"); plt.close(fig); print(out)
