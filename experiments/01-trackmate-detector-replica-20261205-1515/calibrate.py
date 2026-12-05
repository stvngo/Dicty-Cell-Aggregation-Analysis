"""Step 1: find the thresholding rule that reproduces TrackMate's trial_5 spots exactly.

QUALITY in the reference is the integer pixel count of each connected component, so a
variant is right when (almost) every reference spot has a component of identical pixel
count at (nearly) the same place. Also checks the time reversal (movie frame = T-1-f).
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.detect import detect_frame  # noqa: E402
from dictytrack.io import load_movie, load_reference  # noqa: E402
from dictytrack.run import dump_json, provenance, run_dir  # noqa: E402

EXP = Path(__file__).resolve().parent


def score(ref_f: pd.DataFrame, det: pd.DataFrame, tol=1.5):
    """fraction of ref spots with a detection of identical pixel count within tol px."""
    if len(det) == 0 or len(ref_f) == 0:
        return 0.0, 0
    t = cKDTree(det[["POSITION_X", "POSITION_Y"]].to_numpy())
    d, j = t.query(ref_f[["POSITION_X", "POSITION_Y"]].to_numpy(), k=3, distance_upper_bound=tol)
    q = np.append(det.QUALITY.to_numpy(), -1)
    hit = (q[np.minimum(j, len(det))] == ref_f.QUALITY.to_numpy()[:, None]).any(axis=1)
    return float(hit.mean()), len(det)


def main():
    out = run_dir(EXP, "calibrate")
    mov = load_movie("timeconvol")
    T = mov.shape[0]
    ref = load_reference("trial_5").spots
    frames = np.linspace(0, T - 1, 24).astype(int)
    rows = []
    for rev, strict, conn, thr in itertools.product([True, False], [True, False], [4, 8], [98, 99, 100]):
        hits, ndet, nref = [], 0, 0
        for f in frames:
            img = np.asarray(mov[T - 1 - f] if rev else mov[f])
            det = detect_frame(img, f, thr=thr, strict=strict, connectivity=conn, centroid="pixel")
            det = det[det.QUALITY >= 16]  # smallest reference quality
            rf = ref[ref.FRAME == f]
            h, n = score(rf, det)
            hits.append(h * len(rf)); ndet += n; nref += len(rf)
        rows.append(dict(reversed=rev, strict=strict, conn=conn, thr=thr, exact_q_recall=sum(hits) / nref,
                         n_det=ndet, n_ref=nref))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows).sort_values("exact_q_recall", ascending=False)
    df.to_csv(out / "variants.csv", index=False)
    dump_json({"provenance": provenance({"movie_shape": mov.shape, "dtype": str(mov.dtype)}),
               "frames": frames, "best": df.iloc[0].to_dict()}, out / "summary.json")
    print(df.head(8).to_string())


if __name__ == "__main__":
    main()
