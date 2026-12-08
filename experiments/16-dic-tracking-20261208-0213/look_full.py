"""Full-frame view of the combined rule (exp 16): green = spatial-unit detections (exp 14), magenta = added by the
temporal-unit rule (relative contrast >= floor). usage: look_full.py FLOOR MOVIE:FRAME ..."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from dic_track import DICParams, detect_cells, load_exclude
from dictytrack.io import load_movie
from dictytrack.run import run_dir
floor = float(sys.argv[1]); cases = [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[2:]]
out = run_dir(HERE, "look_full")
for m, f in cases:
    st = np.asarray(load_movie(m)[f - 1:f + 2]); ex = load_exclude(m)
    d = detect_cells(st, f, DICParams(noise="combined", rel_dark_min=floor))
    xi = np.clip(d.POSITION_X.round().astype(int), 0, 511); yi = np.clip(d.POSITION_Y.round().astype(int), 0, 511); d = d[~ex[yi, xi]]
    img = st[1].astype(float)
    fig, ax = plt.subplots(figsize=(10, 10), dpi=100)
    ax.imshow(img, cmap="gray", vmin=np.percentile(img, .5), vmax=np.percentile(img, 99.5))
    for r, c in [("spatial", "#2bd65a"), ("temporal", "#ff2bd6")]:
        q = d[d.RULE == r]; ax.plot(q.POSITION_X, q.POSITION_Y, "+", color=c, ms=5, mew=1, label=f"{r}: {len(q)}")
    ax.contour(ex, levels=[.5], colors="y", linewidths=.8); ax.legend(fontsize=9); ax.set_title(f"{m} frame {f}, combined floor {floor}", fontsize=10)
    fig.tight_layout(); fig.savefig(out / f"full_{m}_{f}.png"); plt.close(fig)
print(out)
