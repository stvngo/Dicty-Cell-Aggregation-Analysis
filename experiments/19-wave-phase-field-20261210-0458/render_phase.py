"""Phase video for an exp 19 field run: raw fluorescence (left) | phase map with propagation arrows (right), 30 fps,
every frame. usage: render_phase.py RUN_DIR MOVIE OUT.mp4 [--every 1]"""
import sys
from pathlib import Path
import cv2, imageio.v2 as imageio, numpy as np
from matplotlib import cm
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dictytrack.io import load_movie
R = Path(sys.argv[1]); m = sys.argv[2]; out = sys.argv[3]; every = int(sys.argv[5]) if len(sys.argv) > 5 else 1
d = np.load(R / "field.npz"); z, valid, vg = d["z"], d["valid"], d["valid_grad"]; gx, gy = d["grad_x"], d["grad_y"]; B = int(d["block"]); nb = z.shape[1]
F = load_movie(m); T = F.shape[0]; lut = (cm.twilight_shifted(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
lo, hi = np.percentile(np.asarray(F[T // 2]).astype(np.float32), [1, 99.7])
w = imageio.get_writer(out, fps=30, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=16, ffmpeg_log_level="error")
for f in range(0, T, every):
    a = ndi.gaussian_filter(np.asarray(F[f]).astype(np.float32), 1.0); l2, h2 = np.percentile(a[::4, ::4], [1, 99.7])
    g = np.clip((a - l2) / max(h2 - l2, 1) * 255, 0, 255).astype(np.uint8); left = np.repeat(g[:, :, None], 3, 2)
    idx = ((np.angle(z[f]) + np.pi) / (2 * np.pi) * 255).astype(int).clip(0, 255); rgb = lut[idx]; rgb[~valid[f]] = 110
    right = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_NEAREST)
    k = np.hypot(gx[f].astype(np.float32), gy[f].astype(np.float32))
    for i in range(2, nb, 4):
        for j in range(2, nb, 4):
            if vg[f, i, j] and k[i, j] > 1e-3:
                u, v = -gx[f, i, j] / k[i, j], -gy[f, i, j] / k[i, j]; c = ((j + .5) * B, (i + .5) * B)
                cv2.arrowedLine(right, (int(c[0] - 6 * u), int(c[1] - 6 * v)), (int(c[0] + 6 * u), int(c[1] + 6 * v)), (0, 0, 0), 1, cv2.LINE_AA, tipLength=.4)
    frame = np.concatenate([left, right], axis=1); frame = np.concatenate([np.zeros((28, 1024, 3), np.uint8), frame], axis=0)
    cv2.putText(frame, f"{m}  frame {f}/{T-1}  t = {f*15/60:.1f} min   left: fluorescence | right: phase (dark purple/black ~ cAMP peak), arrows = wave propagation, grey = no data",
                (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    w.append_data(frame)
w.close(); print(out)
