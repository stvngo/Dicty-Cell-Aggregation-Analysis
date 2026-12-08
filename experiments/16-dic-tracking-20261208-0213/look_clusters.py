"""Visual tuning of the DIC cluster threshold (exp 16): cluster outlines for several cl_k values on dense, streaming
and aggregate frames of each movie, with the cell detections that remain outside clusters."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from dic_track import DICParams, detect_frame, load_exclude
from dictytrack.io import load_movie
from dictytrack.run import run_dir
out = run_dir(HERE, "look_clusters")
ks = [float(v) for v in sys.argv[1:]] or [4.0, 6.0, 8.0]
for m, fr in [("5_1_dic", [400, 2000, 3800]), ("5_2_dic", [400, 1900, 3600]), ("31_2_dic", [300, 1500, 2850])]:
    mv = load_movie(m); ex = load_exclude(m); h = 96; cx = cy = 256
    fig, ax = plt.subplots(len(fr), len(ks), figsize=(5 * len(ks), 5 * len(fr)), dpi=90, squeeze=False)
    for i, f in enumerate(fr):
        st = np.asarray(mv[f - 1:f + 2]); img = st[1].astype(float); c = img[cy - h:cy + h, cx - h:cx + h]
        for j, k in enumerate(ks):
            lab, cl, cells = detect_frame(st, f, DICParams(cl_k=k), ex)
            a = ax[i, j]; a.imshow(img, cmap="gray", vmin=np.percentile(c, .5), vmax=np.percentile(c, 99.5))
            a.contour(lab > 0, levels=[.5], colors="#ff2bd6", linewidths=1)
            w = cells[cells.POSITION_X.between(cx - h, cx + h) & cells.POSITION_Y.between(cy - h, cy + h)]
            a.plot(w.POSITION_X, w.POSITION_Y, ".", color="#2bd65a", ms=3)
            a.set_xlim(cx - h, cx + h); a.set_ylim(cy + h, cy - h); a.set_xticks([]); a.set_yticks([])
            a.set_title(f"{m} f{f} | cl_k={k:g}: {len(cl)} clusters, {len(cells)} cells", fontsize=8)
    fig.tight_layout(); fig.savefig(out / f"clusters_{m}.png"); plt.close(fig)
print(out)
