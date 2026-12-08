"""Visual tuning: brightfield detections (several settings) on DIC/c1 crops, next to the time-convolved fluorescence."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from brightfield_detect import BFParams, detect_frame, detect_frame_multiscale
from dictytrack.io import load_movie
from dictytrack.run import run_dir
out = run_dir(HERE, "look")
cfgs = [("r3 snr3 dark2", BFParams(radius=3.0)), ("multi r2-4 snr2 dark1", BFParams(radii=(2.0, 2.5, 3.0, 3.5, 4.0), k_snr=2.0, k_dark=1.0)),
        ("multi r2-4 snr2.5 dark1.5", BFParams(radii=(2.0, 2.5, 3.0, 3.5, 4.0), k_snr=2.5, k_dark=1.5))]
for bf, fl, f, (cx, cy) in [("31_2_dic", "31_2_timeconvol", 1500, (240, 240)), ("5_1_dic", "5_1_timeconvol", 1000, (240, 240)),
                            ("5_1_dic", "5_1_timeconvol", 300, (240, 240)), ("5_2_dic", "5_2_timeconvol", 2000, (256, 256))]:
    B = load_movie(bf); F = load_movie(fl); h = 64
    sl = (slice(cy - h, cy + h), slice(cx - h, cx + h))
    fig, axs = plt.subplots(1, len(cfgs) + 1, figsize=(4 * (len(cfgs) + 1), 4.3), dpi=100)
    axs[0].imshow(np.asarray(F[f])[sl], cmap="gray", vmin=0, vmax=255); axs[0].set_title(f"{fl} f{f}", fontsize=8)
    img = np.asarray(B[f]).astype(float); lo, hi = np.percentile(img, [1, 99])
    for ax, (name, p) in zip(axs[1:], cfgs):
        d = (detect_frame_multiscale if p.radii else detect_frame)(np.asarray(B[max(0, f - p.t_avg): f + p.t_avg + 1]), f, p)
        d = d[d.POSITION_X.between(cx - h, cx + h) & d.POSITION_Y.between(cy - h, cy + h)]
        ax.imshow(img[sl], cmap="gray", vmin=lo, vmax=hi, extent=(cx - h - .5, cx + h - .5, cy + h - .5, cy - h - .5))
        ax.plot(d.POSITION_X, d.POSITION_Y, "+", color="#ff2bd6", ms=6, mew=1.2)
        ax.set_title(f"{bf} f{f} | {name}: {len(d)}", fontsize=8)
    for ax in axs: ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(out / f"look_{bf}_f{f}.png"); plt.close(fig)
print(out)
