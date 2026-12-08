"""Early-contrast check (exp 17, part B): why do 5_1 / 5_2 miss cells in the bright centre during the first few hundred
frames (user review of exp 16; -27% detections in the centre vs frames 400-600, 31_2 flat)?

Brightness-driven (camera / optics compress contrast at high intensity) vs time-driven (cells change, e.g. settle):
(1) image-level contrast, independent of what was detected: in the centre (200 px) and the periphery (outside a
    300 px disc, inside the masks), the spread (75th - 25th pct) of relative darkness (local bg - image) / local bg.
(2) detected cells: relative contrast (local bg - darkest 3x3 mean within 1 px) / local bg, binned by local
    background level and time; if the curves for different times collapse onto one curve of local brightness,
    contrast is brightness-driven.
(3) the same cells: tracklets alive at frame 50 +- 10 and at 400 +- 30 (exp 16 tracklets), contrast at both ends.
usage: contrast_check.py MOVIE_DIC"""
import glob, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
E16 = HERE.parent / "16-dic-tracking-20261208-0213"
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(E16))
from dic_track import load_exclude
from tracklets import tracklets
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir


def local_bg(img):
    s = ndi.gaussian_filter(img, 1.0); return ndi.zoom(ndi.percentile_filter(s[::4, ::4], 80, size=9), 4, order=1)[:512, :512]


def main():
    m = sys.argv[1]; out = run_dir(HERE, f"contrast_check-{m}")
    mv = load_movie(m); T = mv.shape[0]; ex = load_exclude(m)
    yy, xx = np.mgrid[0:512, 0:512]; r = np.hypot(xx - 256, yy - 256)
    centre = (np.abs(xx - 256) < 100) & (np.abs(yy - 256) < 100); periph = (r > 150) & ~ex
    R16 = sorted(glob.glob(str(E16 / f"runs/*-{m}")))[-1]
    cells = pd.read_parquet(R16 + "/cells.parquet", columns=["ID", "FRAME", "POSITION_X", "POSITION_Y"])
    frames = list(range(5, 800, 15)) + list(range(800, T, 150))
    img_rows, cell_rows = [], []
    for f in frames:
        a = np.asarray(mv[f]).astype(np.float32); B = local_bg(a); rd = (B - ndi.uniform_filter(a, 3)) / B
        for name, msk in [("centre", centre), ("periphery", periph)]:
            q = np.percentile(rd[msk], [25, 75])
            img_rows.append({"FRAME": f, "region": name, "bg_level": float(np.median(B[msk])), "darkness_IQR": float(q[1] - q[0])})
        c = cells[cells.FRAME == f]
        if len(c):
            m3 = ndi.uniform_filter(a, 3); mn = ndi.minimum_filter(m3, 3)
            yi = np.clip(c.POSITION_Y.round().astype(int), 0, 511); xi = np.clip(c.POSITION_X.round().astype(int), 0, 511)
            cell_rows.append(pd.DataFrame({"ID": c.ID.to_numpy(), "FRAME": f, "bg": B[yi, xi], "rel_contrast": (B[yi, xi] - mn[yi, xi]) / B[yi, xi],
                                           "centre": centre[yi, xi]}))
    im = pd.DataFrame(img_rows); im.to_csv(out / "image_contrast.csv", index=False)
    cr = pd.concat(cell_rows, ignore_index=True); cr.to_parquet(out / "cell_contrast.parquet")
    # (3) same cells: tracklets spanning both windows
    ce = pd.read_parquet(R16 + "/cell_edges.parquet"); st = tracklets(cells.assign(POSITION_X=cells.POSITION_X), ce)
    tl_of = st.set_index("ID").TL
    cr["TL"] = tl_of.reindex(cr.ID).to_numpy()
    e = cr[cr.FRAME.between(40, 60)].groupby("TL")[["rel_contrast", "bg"]].mean(); l_ = cr[cr.FRAME.between(370, 430)].groupby("TL")[["rel_contrast", "bg"]].mean()
    same = e.join(l_, lsuffix="_early", rsuffix="_late", how="inner")
    # figure
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), dpi=100)
    for name, g in im.groupby("region"):
        ax[0].plot(g.FRAME, g.darkness_IQR, label=name)
    ax[0].set_xlim(0, min(T, 1500)); ax[0].set_xlabel("frame"); ax[0].set_ylabel("IQR of relative darkness"); ax[0].set_title("image-level contrast (all pixels)", fontsize=9); ax[0].legend(fontsize=8)
    cr["tw"] = pd.cut(cr.FRAME, [0, 100, 300, 600, 1000, T], right=False)
    bins = np.quantile(cr.bg, np.linspace(0, 1, 13))
    for k, (tw, g) in enumerate(cr.groupby("tw", observed=True)):
        mid = g.groupby(pd.cut(g.bg, bins), observed=True).rel_contrast.median()
        ax[1].plot([iv.mid for iv in mid.index], mid.values, "o-", ms=3, color=plt.cm.viridis(k / 4), label=f"frames {tw.left}-{tw.right}")
    ax[1].set_xlabel("local background level (raw counts)"); ax[1].set_ylabel("median relative contrast of detected cells"); ax[1].legend(fontsize=7)
    ax[1].set_title("contrast vs local brightness, by time window", fontsize=9)
    if len(same):
        ax[2].scatter(same.rel_contrast_early, same.rel_contrast_late, s=3, alpha=.3); lim = [0, float(np.percentile(same.values[:, [0, 2]], 99))]
        ax[2].plot(lim, lim, "k--", lw=.8); ax[2].set_xlabel("relative contrast, frames 40-60"); ax[2].set_ylabel("same tracklet, frames 370-430")
        ax[2].set_title(f"same cells (n = {len(same)} tracklets)", fontsize=9)
    fig.suptitle(f"{m}: early-contrast check", fontsize=10); fig.tight_layout(); fig.savefig(out / "contrast_check.png"); plt.close(fig)
    ic = im.pivot_table(index="FRAME", columns="region", values=["darkness_IQR", "bg_level"])
    res = {"provenance": provenance(), "movie": m, "exp16_run": R16,
           "image_IQR_first50_vs_400_600": {reg: [float(im[(im.region == reg) & (im.FRAME < 50)].darkness_IQR.mean()), float(im[(im.region == reg) & im.FRAME.between(400, 600)].darkness_IQR.mean())] for reg in ["centre", "periphery"]},
           "bg_level_first50_vs_400_600": {reg: [float(im[(im.region == reg) & (im.FRAME < 50)].bg_level.mean()), float(im[(im.region == reg) & im.FRAME.between(400, 600)].bg_level.mean())] for reg in ["centre", "periphery"]},
           "same_cells": {"n": len(same), "median_early": float(same.rel_contrast_early.median()) if len(same) else None, "median_late": float(same.rel_contrast_late.median()) if len(same) else None,
                          "median_ratio_late_over_early": float((same.rel_contrast_late / same.rel_contrast_early).median()) if len(same) else None,
                          "bg_ratio_late_over_early": float((same.bg_late / same.bg_early).median()) if len(same) else None}}
    dump_json(res, out / "summary.json"); print({k: v for k, v in res.items() if k not in ("provenance", "exp16_run")})


if __name__ == "__main__":
    main()
