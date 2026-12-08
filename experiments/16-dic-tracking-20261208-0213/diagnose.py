"""Step 1 of exp 16: diagnose the DIC movies before tracking on them.

(a) Global brightness over time: the user saw the DIC movies dim from the start until frame ~1000-1300 and then
    plateau (5_1, 5_2), or dim throughout (31_2). Per sampled frame: median, 80th percentile ("background"), robust
    high-pass noise, noise / background, and a 4x4 grid of tile medians (is the dimming uniform across the field?).
(b) Does the dimming affect exp 14's detections? Per sampled frame: number of exp 14 detections, their median SNR and
    darkness (both in noise units), and their raw relative contrast (local background - cell) / local background.
(c) Fixed and growing dark structures: the user saw the round petri-dish edge (top right, dark throughout) and, in
    31_2, a separate organism growing on the right / top right. Maps: per-pixel fraction of sampled frames that are
    "dark" (darkness > 2 noise units after 4 px smoothing), exp 14 detection density, and normalised mean images
    of the first / middle / last 10%.
usage: diagnose.py MOVIE_DIC [--step 10]
"""
import argparse, glob, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "14-brightfield-detection-20261207-0225"))
from brightfield_detect import BFParams, darkness
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir

E14 = {"5_1_dic": "5_1_timeconvol", "5_2_dic": "5_2_timeconvol", "31_2_dic": "31_2_timeconvol"}


def robust_sigma(x):
    x = x[np.isfinite(x)]; return 1.4826 * np.median(np.abs(x - np.median(x)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("movie"); ap.add_argument("--step", type=int, default=10)
    a = ap.parse_args()
    out = run_dir(HERE, f"diagnose-{a.movie}")
    mv = load_movie(a.movie); T, H, W = mv.shape; frames = np.arange(0, T, a.step)
    P = BFParams(radii=(2.0, 2.5, 3.0, 3.5, 4.0), k_snr=2.5, k_dark=1.5, t_avg=1)
    rows, tiles = [], []
    dark_count = np.zeros((H, W), np.float32); nd = 0
    for f in frames:
        img = np.asarray(mv[f]).astype(np.float32)
        hp = img - ndi.gaussian_filter(img, 2.0)
        bg = np.percentile(img, 80)
        rows.append({"FRAME": int(f), "med": float(np.median(img)), "p80_background": float(bg), "p5": float(np.percentile(img, 5)),
                     "noise_hp": float(robust_sigma(hp[::2, ::2])), "noise_over_bg": float(robust_sigma(hp[::2, ::2]) / bg)})
        tiles.append(np.median(img.reshape(4, H // 4, 4, W // 4), axis=(1, 3)).ravel())
        if f % 50 == 0:
            d = ndi.gaussian_filter(darkness(img, P), 4.0); dark_count += d > 2.0; nd += 1
    st = pd.DataFrame(rows); tl = np.array(tiles)
    st.to_csv(out / "brightness.csv", index=False)
    # exp 14 detections per sampled frame
    R = [r for r in sorted(glob.glob(str(HERE.parent / f"14-*/runs/*-{E14[a.movie]}"))) if "superseded" not in r][-1]
    sp = pd.read_parquet(R + "/spots.parquet")
    g = sp[sp.FRAME.isin(frames)].groupby("FRAME")
    det = pd.DataFrame({"n_det": g.size(), "snr_med": g.SNR.median(), "dark_med": g.DARK.median()})
    # raw relative contrast of the detections (local 80th-pct background in 33 px vs 3x3 mean at the spot), every 50 frames
    rc = []
    for f in frames[frames % 50 == 0]:
        img = np.asarray(mv[f]).astype(np.float32); s = sp[sp.FRAME == f]
        if len(s) == 0: continue
        small = ndi.percentile_filter(img[::4, ::4], 80, size=9); Bl = ndi.zoom(small, 4, order=1)[:H, :W]
        m3 = ndi.uniform_filter(img, 3)
        y = np.clip(s.POSITION_Y.round().astype(int), 0, H - 1); x = np.clip(s.POSITION_X.round().astype(int), 0, W - 1)
        rc.append({"FRAME": int(f), "rel_contrast_med": float(np.median((Bl[y, x] - m3[y, x]) / Bl[y, x]))})
    st = st.merge(det, left_on="FRAME", right_index=True, how="left").merge(pd.DataFrame(rc), on="FRAME", how="left")
    st.to_csv(out / "brightness.csv", index=False)
    # --- figure 1: brightness and detection vs time
    fig, ax = plt.subplots(4, 1, figsize=(9, 10), dpi=110, sharex=True)
    ax[0].plot(st.FRAME, st.p80_background, label="background (80th pct)"); ax[0].plot(st.FRAME, st.med, label="median", lw=1)
    ax[0].plot(st.FRAME, st.p5, label="5th pct (dark objects)", lw=1); ax[0].set_ylabel("raw intensity"); ax[0].legend(fontsize=7)
    for i in range(16):
        ax[1].plot(st.FRAME, tl[:, i] / tl[0, i], lw=.7, color=plt.cm.viridis(i / 15))
    ax[1].set_ylabel("tile median / frame-0 value\n(16 tiles, 128 px)")
    ax[2].plot(st.FRAME, st.noise_over_bg, label="high-pass noise / background"); ax[2].set_ylabel("relative noise")
    a2 = ax[2].twinx(); a2.plot(st.dropna(subset=["rel_contrast_med"]).FRAME, st.dropna(subset=["rel_contrast_med"]).rel_contrast_med, "C3.-", ms=3)
    a2.set_ylabel("detections: relative contrast", color="C3")
    ax[3].plot(st.FRAME, st.n_det, label="exp 14 detections / frame"); ax[3].set_ylabel("detections")
    a3 = ax[3].twinx(); a3.plot(st.FRAME, st.snr_med, "C1", lw=1); a3.set_ylabel("median SNR", color="C1")
    ax[3].set_xlabel("frame"); fig.suptitle(f"{a.movie}: brightness and detection over time", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "brightness_vs_time.png"); plt.close(fig)
    # --- figure 2: maps
    dens, _, _ = np.histogram2d(sp.POSITION_Y, sp.POSITION_X, bins=[H // 4, W // 4], range=[[0, H], [0, W]])
    def nmean(lo, hi):
        fr = np.arange(int(lo * T), int(hi * T), max(1, T // 200))
        return np.mean([np.asarray(mv[f]).astype(np.float32) / np.median(mv[f]) for f in fr], axis=0)
    fig, ax = plt.subplots(2, 3, figsize=(13, 9), dpi=100)
    for k, (lo, hi, t) in enumerate([(0, .1, "first 10%"), (.45, .55, "middle 10%"), (.9, 1, "last 10%")]):
        m = nmean(lo, hi); ax[0, k].imshow(m, cmap="gray", vmin=np.percentile(m, 1), vmax=np.percentile(m, 99.5)); ax[0, k].set_title(f"mean image / frame median, {t}", fontsize=9)
    im = ax[1, 0].imshow(dark_count / nd, cmap="magma", vmin=0, vmax=1); ax[1, 0].set_title("fraction of frames dark (darkness > 2)", fontsize=9); plt.colorbar(im, ax=ax[1, 0], fraction=.046)
    im = ax[1, 1].imshow(np.log10(1 + dens), cmap="viridis", extent=(0, W, H, 0)); ax[1, 1].set_title("exp 14 detection density (log10, 4 px bins)", fontsize=9); plt.colorbar(im, ax=ax[1, 1], fraction=.046)
    late = sp[sp.FRAME > 0.8 * T]; dl, _, _ = np.histogram2d(late.POSITION_Y, late.POSITION_X, bins=[H // 4, W // 4], range=[[0, H], [0, W]])
    im = ax[1, 2].imshow(np.log10(1 + dl), cmap="viridis", extent=(0, W, H, 0)); ax[1, 2].set_title("detection density, last 20% of frames", fontsize=9); plt.colorbar(im, ax=ax[1, 2], fraction=.046)
    for x in ax.ravel(): x.set_xticks([0, 128, 256, 384, 511]); x.set_yticks([0, 128, 256, 384, 511]); x.tick_params(labelsize=6)
    fig.suptitle(f"{a.movie}: fixed and growing dark structures", fontsize=10); fig.tight_layout(); fig.savefig(out / "maps.png"); plt.close(fig)
    np.save(out / "dark_fraction.npy", dark_count / nd)
    s0 = st.iloc[:5].mean(numeric_only=True); s1 = st.iloc[-5:].mean(numeric_only=True)
    res = {"provenance": provenance(), "movie": a.movie, "frames": int(T), "exp14_run": R,
           "background_first_last": [float(s0.p80_background), float(s1.p80_background)], "background_ratio_last_first": float(s1.p80_background / s0.p80_background),
           "noise_over_bg_first_last": [float(s0.noise_over_bg), float(s1.noise_over_bg)],
           "corr_ndet_background": float(st[["n_det", "p80_background"]].corr().iloc[0, 1]),
           "corr_snr_background": float(st[["snr_med", "p80_background"]].corr().iloc[0, 1])}
    dump_json(res, out / "summary.json"); print({k: v for k, v in res.items() if k != "provenance"})


if __name__ == "__main__":
    main()
