"""Generate a synthetic benchmark movie with ground truth.

usage: python generate.py --preset full [--seed 0] [--set key=value ...] [--tag name]

Writes runs/<ts>-<tag>/:
  movie.npy      (T, 512, 512) uint8, the time-convolved rendering (np.load(..., mmap_mode="r"))
  movie.tif      same, for Fiji/TrackMate (uncompressed)
  gt.parquet     ground truth, one row per (cell, frame) inside the view (see dictytrack/synth.py)
  params.json    SynthParams
  centers.npy    aggregation centres
  summary.json   provenance + counts
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.run import dump_json, provenance, run_dir  # noqa: E402
from dictytrack.synth import PRESETS, SynthParams, generate, preset  # noqa: E402

EXP = Path(__file__).resolve().parent


def parse_set(kvs):
    out = {}
    fields = SynthParams.__dataclass_fields__
    for kv in kvs:
        k, v = kv.split("=")
        typ = type(fields[k].default)
        out[k] = (v.lower() == "true") if typ is bool else typ(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="full", choices=sorted(PRESETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-tif", action="store_true")
    a = ap.parse_args()
    p = preset(a.preset, seed=a.seed, **parse_set(a.set))
    out = run_dir(EXP, a.tag or f"synth_{a.preset}_s{a.seed}")
    logf = open(out / "log.txt", "w")

    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()

    t0 = time.time()
    movie, gt, sim = generate(p, log=log)
    np.save(out / "movie.npy", movie)
    if not a.no_tif:
        tifffile.imwrite(out / "movie.tif", movie, imagej=True)
    gt.to_parquet(out / "gt.parquet")
    np.save(out / "centers.npy", sim["centers"])
    dump_json(p.to_dict(), out / "params.json")
    per = gt.groupby("FRAME").size()
    summ = {"preset": a.preset, "seconds": time.time() - t0, "n_cells_total": int(gt.CELL_ID.nunique()),
            "cells_in_view_first": int(per.iloc[0]), "cells_in_view_last": int(per.iloc[-1]),
            "frac_dim_peak_solo_lt99": float((gt.PEAK_SOLO < 99).mean()),
            "frac_dim_brightness_lt99": float((gt.BRIGHTNESS < 99).mean())}
    dump_json(provenance({"params": p.to_dict(), **summ}), out / "summary.json")
    log(summ)
    print(out)


if __name__ == "__main__":
    main()
