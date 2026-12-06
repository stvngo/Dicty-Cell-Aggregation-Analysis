"""Calibration targets from the REAL movie (Capture 4 pos 1, highdensity_timeconvol).

Writes runs/<ts>-real_stats/: frame_stats.csv (intensity percentiles, visible-cell peak counts),
spot_stats.csv (threshold-99 replica spots/frame, areas, per-edge displacement, forward time),
acf.json (pixel temporal autocorrelation), area_hist.json.

Also fits the temporal kernel of the "time convolution" on movie 5_1, the only movie for which
both the raw stack and its time-convolved export exist (kernel_fit.csv).

usage: python calibrate_real.py [--skip-kernel]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.io import REPO, load_movie  # noqa: E402
from dictytrack.run import dump_json, provenance, run_dir  # noqa: E402
from dictytrack.synth_stats import area_hist, frame_stats, pixel_acf, spot_stats  # noqa: E402

EXP = Path(__file__).resolve().parent
DET = REPO / "experiments/01-trackmate-detector-replica-20261205-1515/runs/20261205-152739-detect_all/spots_all.parquet"
TRK = REPO / "experiments/02-akt-replica-20261205-1540/runs/20261205-154632-sw_m3"
N = 4000


def cached_timeconvol():
    p = REPO / "experiments/_cache/timeconvol.npy"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, np.asarray(load_movie("timeconvol", memmap=False)))
    return np.load(p, mmap_mode="r")


def fit_kernel(out: Path):
    """Correlate 5_1_time_convolution with candidate (spatial filter, temporal kernel) applied to 5_1 raw."""
    import tifffile
    from scipy.ndimage import gaussian_filter1d, maximum_filter, uniform_filter, uniform_filter1d
    raw = tifffile.imread(REPO / "data/raw/5_1.tif", key=range(1300, 1900)).astype(np.float32)[:, 100:260, 100:260]
    conv = tifffile.imread(REPO / "data/raw/5_1_time_convolution.tif", key=range(1300, 1900)).astype(np.float32)[:, 100:260, 100:260]
    sl = slice(200, 400)
    C = conv[sl, 10:-10, 10:-10]; C = (C - C.mean()) / C.std()

    def score(F):
        F = F[sl, 10:-10, 10:-10]; F = (F - F.mean()) / F.std(); return float((C * F).mean())
    rows = []
    temporal = {f"box{w}": (lambda a, w=w: uniform_filter1d(a, w, axis=0)) for w in (1, 11, 31, 41, 51, 61, 81, 101)}
    temporal.update({f"gauss{s}": (lambda a, s=s: gaussian_filter1d(a, s, axis=0)) for s in (10, 15, 20, 30)})
    for tn, T in temporal.items():
        Tr = T(raw)
        for sn, S in [("none", lambda a: a), ("mean5", lambda a: uniform_filter(a, (1, 5, 5))),
                      ("mean7", lambda a: uniform_filter(a, (1, 7, 7))), ("max3", lambda a: maximum_filter(a, (1, 3, 3))),
                      ("max5", lambda a: maximum_filter(a, (1, 5, 5))), ("max7", lambda a: maximum_filter(a, (1, 7, 7)))]:
            rows.append({"temporal": tn, "spatial": sn, "corr": score(S(Tr))})
    df = pd.DataFrame(rows).sort_values("corr", ascending=False)
    df.to_csv(out / "kernel_fit.csv", index=False)
    print(df.head(10).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-kernel", action="store_true")
    a = ap.parse_args()
    out = run_dir(EXP, "real_stats")
    dump_json(provenance({"det": DET, "trk": TRK}), out / "summary.json")
    if not a.skip_kernel:
        fit_kernel(out)
    m = cached_timeconvol()
    fs = frame_stats(m, range(0, N, 50))
    fs.to_csv(out / "frame_stats.csv", index=False)
    print(fs.iloc[::8].to_string())
    det = pd.read_parquet(DET)
    det["FRAME"] = N - 1 - det.FRAME                                    # forward time
    tr_s = pd.read_parquet(TRK / "spots.parquet"); tr_e = pd.read_parquet(TRK / "edges.parquet")
    tr_s["FRAME"] = N - 1 - tr_s.FRAME
    tr_e = tr_e.rename(columns={"SPOT_SOURCE_ID": "SPOT_TARGET_ID", "SPOT_TARGET_ID": "SPOT_SOURCE_ID"})
    ss = spot_stats(tr_s, tr_e, N, 100)
    ss.to_csv(out / "spot_stats.csv", index=False)
    print(ss.to_string())
    acf = {f"{t0}-{t1}": pixel_acf(m, t0, t1) for t0, t1 in [(0, 500), (500, 1500), (1500, 2500), (2500, 4000)]}
    dump_json(acf, out / "acf.json")
    ah = {f"{lo}-{hi}": area_hist(det, range(lo, hi)).tolist() for lo, hi in [(0, 300), (300, 1000), (1000, 2000), (2000, 4000)]}
    dump_json(ah, out / "area_hist.json")
    print(acf, ah)


if __name__ == "__main__":
    main()
