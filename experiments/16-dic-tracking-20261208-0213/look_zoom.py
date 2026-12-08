"""Zoom on a region of a DIC movie with a 16 px grid (mask placement, exp 16). usage: look_zoom.py MOVIE X0 X1 Y0 Y1 F1 F2 ..."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dictytrack.io import load_movie
from dictytrack.run import run_dir
m = sys.argv[1]; x0, x1, y0, y1 = map(int, sys.argv[2:6]); frames = [int(v) for v in sys.argv[6:]]
out = run_dir(HERE, "look_zoom"); mv = load_movie(m)
fig, ax = plt.subplots(1, len(frames), figsize=(4.2 * len(frames) * (x1 - x0) / (y1 - y0) + 1, 4.6), dpi=110)
for a, f in zip(np.atleast_1d(ax), frames):
    img = np.asarray(mv[f]).astype(float); c = img[y0:y1, x0:x1]
    a.imshow(c, cmap="gray", vmin=np.percentile(c, .5), vmax=np.percentile(c, 99.5), extent=(x0 - .5, x1 - .5, y1 - .5, y0 - .5))
    for g in range(0, 512, 16):
        a.axhline(g, color="c", lw=.25); a.axvline(g, color="c", lw=.25)
    a.set_xlim(x0, x1); a.set_ylim(y1, y0); a.set_xticks(range(x0, x1 + 1, 32)); a.set_yticks(range(y0, y1 + 1, 32)); a.tick_params(labelsize=6)
    a.set_title(f"{m} frame {f}", fontsize=8)
fig.tight_layout(); fig.savefig(out / f"zoom_{m}_{x0}_{y0}.png"); plt.close(fig); print(out)
