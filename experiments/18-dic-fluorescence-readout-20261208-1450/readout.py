"""Step 2 of exp 18: fluorescence readout at every DIC cell detection (exp 16's detections; linking-independent).
Raw fluorescence frame (same index; register.py: zero shift, zero lag) -> light Gaussian (0.7 px) -> mean in a disc of
radius DISC px at the detection, minus the local background (20th percentile of the frame in ~36 px windows: the
fluorescent cells are bright on a dark background, Flamindo2 goes DARK when intracellular cAMP is high).
Writes runs/<ts>-readout-<movie>/readout.parquet: ID, FRAME, S (background-subtracted signal, counts), BG, NOISE
(robust spread of the frame's background-subtracted pixels / sqrt(disc area): noise of S). usage: readout.py MOVIE"""
import glob, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
E16 = HERE.parent / "16-dic-tracking-20261208-0213"
sys.path.insert(0, str(HERE.parent))
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
DISC = 2.5
yy, xx = np.mgrid[-3:4, -3:4]; KER = (np.hypot(xx, yy) <= DISC).astype(np.float32); KER /= KER.sum(); NPIX = int((np.hypot(xx, yy) <= DISC).sum())


def frame_maps(a):
    a = ndi.gaussian_filter(a.astype(np.float32), 0.7)
    bg = ndi.zoom(ndi.percentile_filter(a[::4, ::4], 20, size=9), 4, order=1)[:512, :512]
    sub = a - bg; disc = ndi.convolve(sub, KER, mode="nearest")
    low = sub[sub < np.percentile(sub, 50)]; noise = 1.4826 * np.median(np.abs(low - np.median(low))) / np.sqrt(NPIX)
    return disc, bg, noise


def _work(args):
    movie, frames, pos = args
    F = load_movie(movie); out = []
    for f in frames:
        disc, bg, noise = frame_maps(np.asarray(F[f])); p = pos.get(f)
        if p is None: continue
        xi = np.clip(np.round(p[:, 1]).astype(int), 0, 511); yi = np.clip(np.round(p[:, 2]).astype(int), 0, 511)
        out.append(pd.DataFrame({"ID": p[:, 0].astype(np.int64), "FRAME": f, "S": disc[yi, xi], "BG": bg[yi, xi], "NOISE": np.float32(noise)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    m = sys.argv[1]; out = run_dir(HERE, f"readout-{m}"); t0 = time.time()
    R16 = sorted(glob.glob(str(E16 / f"runs/*-{m}_dic")))[-1]
    cells = pd.read_parquet(R16 + "/cells.parquet", columns=["ID", "FRAME", "POSITION_X", "POSITION_Y"])
    T = load_movie(m).shape[0]
    grp = {f: g[["ID", "POSITION_X", "POSITION_Y"]].to_numpy() for f, g in cells.groupby("FRAME")}
    chunks = [list(range(i, min(i + 100, T))) for i in range(0, T, 100)]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as ex:
        dfs = list(ex.map(_work, [(m, c, {f: grp[f] for f in c if f in grp}) for c in chunks]))
    r = pd.concat(dfs, ignore_index=True); r.to_parquet(out / "readout.parquet")
    dump_json({"provenance": provenance(), "movie": m, "exp16_run": R16, "disc_radius": DISC, "spots": len(r), "seconds": time.time() - t0,
               "S_median_by_quarter": [float(r[(r.FRAME >= q * T // 4) & (r.FRAME < (q + 1) * T // 4)].S.median()) for q in range(4)],
               "snr_median": float((r.S / r.NOISE).median())}, out / "summary.json")
    print(m, len(r), f"{time.time() - t0:.0f}s", "S/NOISE median", float((r.S / r.NOISE).median()))


if __name__ == "__main__":
    main()
