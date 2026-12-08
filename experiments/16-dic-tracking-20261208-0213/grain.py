"""Is the fine background grain of the DIC movies static (fixed pattern)? (exp 16)
For pairs of frames, correlation of the high-pass image (f - gaussian(f, 2)) / background, over pixels that are
background in both frames (no dark object within 4 px), at lags 2, 50, 500 frames. Then the fixed-pattern estimate:
per-pixel median of that relative high-pass over 200 frames spread over the whole movie (cells move, so they drop out),
saved to grain/<movie>.npy, and the correlation of a frame's grain with it."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
out = run_dir(HERE, "grain"); (HERE / "grain").mkdir(exist_ok=True); rows = []
def rel_hp(img):
    img = img.astype(np.float32); s = ndi.gaussian_filter(img, 1.0)
    bg = ndi.zoom(ndi.percentile_filter(s[::4, ::4], 80, size=16), 4, order=1)
    return (img - ndi.gaussian_filter(img, 2.0)) / bg, (bg - s) / bg
for m in ["5_1_dic", "5_2_dic", "31_2_dic"]:
    mv = load_movie(m); T = mv.shape[0]
    fr = np.linspace(0, T - 1, 200).astype(int)
    hps = np.stack([rel_hp(np.asarray(mv[f]))[0] for f in fr])
    fpn = np.median(hps, axis=0); np.save(HERE / "grain" / f"{m}.npy", fpn.astype(np.float32))
    for f0 in [int(.15 * T), int(.5 * T), int(.9 * T)]:
        h0, d0 = rel_hp(np.asarray(mv[f0]))
        for lag in [2, 50, 500]:
            f1 = min(f0 + lag, T - 1) if f0 + lag < T else f0 - lag
            h1, d1 = rel_hp(np.asarray(mv[f1]))
            bgm = ~ndi.binary_dilation((ndi.gaussian_filter(d0, 1) > 0.05) | (ndi.gaussian_filter(d1, 1) > 0.05), iterations=4)
            rows.append({"movie": m, "frame": f0, "lag": lag, "bg_frac": float(bgm.mean()), "corr_hp": float(np.corrcoef(h0[bgm], h1[bgm])[0, 1]),
                         "corr_with_fpn": float(np.corrcoef(h0[bgm], fpn[bgm])[0, 1]), "hp_std": float(h0[bgm].std()),
                         "resid_std_after_fpn": float((h0 - fpn)[bgm].std())})
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.4), dpi=100)
    ax[0].imshow(fpn, cmap="gray", vmin=-.03, vmax=.03); ax[0].set_title(f"{m}: median relative high-pass (fixed pattern)", fontsize=9)
    c = fpn[200:328, 200:328]; ax[1].imshow(c, cmap="gray", vmin=-.03, vmax=.03); ax[1].set_title("centre 128 px", fontsize=9)
    fig.tight_layout(); fig.savefig(out / f"grain_{m}.png"); plt.close(fig)
df = pd.DataFrame(rows); df.to_csv(out / "grain_corr.csv", index=False); print(df.round(3).to_string())
dump_json({"provenance": provenance(), "rows": rows}, out / "summary.json"); print(out)
