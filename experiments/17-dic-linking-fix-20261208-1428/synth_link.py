"""Linking variants against cell-level ground truth (exp 03 benchmarks; Tracker A's absolute LoG detections), with and
without 20% of the detections deleted at random (mimicking the under-detected early DIC frames, which is when the
Kalman filters coast and the long straight links appear). Also counts links longer than 10 px."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "11-background-relative-detection-20261207-0018"))
sys.path.insert(0, str(HERE.parent / "03-synthetic-benchmark-20261205-1552"))
from variants import VARIANTS
from synth_robustness import BENCHES, KEYS
from dictytrack import detectors as D
from dictytrack.akt import track
from dictytrack.gt_metrics import score
from dictytrack.run import dump_json, provenance, run_dir
from pipeline import load_bench
out = run_dir(HERE, "synth_link"); rows = []; rng = np.random.default_rng(17)
for b, path in BENCHES.items():
    mv, gt, _ = load_bench(path); mv = np.asarray(mv[:]); T = mv.shape[0]
    sp0 = D.run_movie(D.log_blobs, mv, ((f, f) for f in range(T)), n_jobs=16, radius=3.0, min_quality=3.0, min_intensity=40)
    sp0["AREA"] = np.pi * 9; sp0["RADIUS"] = 3.0
    for drop in [0.0, 0.2]:
        sp = sp0[rng.random(len(sp0)) >= drop].reset_index(drop=True) if drop else sp0
        for name, prm in VARIANTS.items():
            t0 = time.time(); ed = track(sp[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], prm, log=lambda *a: None)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]
            m = score(gt, sp, ed); p = sp.set_index("ID")
            L = np.hypot(*(p.reindex(ed.SPOT_TARGET_ID)[["POSITION_X", "POSITION_Y"]].to_numpy() - p.reindex(ed.SPOT_SOURCE_ID)[["POSITION_X", "POSITION_Y"]].to_numpy()).T)
            rows.append({"bench": b, "dropped": drop, "variant": name, "links": len(ed), "links_gt10px_per1000": round(1000 * float((L > 10).mean()), 3),
                         "seconds": round(time.time() - t0), **{k: m[k] for k in KEYS if k.startswith(("LNK", "FOLLOW", "SWITCH", "IDF1", "VEL5"))}})
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
df = pd.DataFrame(rows)
with open(out / "table.md", "w") as fh:
    for (b, d), g in df.groupby(["bench", "dropped"], sort=False):
        fh.write(f"### {b} / {int(d * 100)}% detections dropped\n\n{g.drop(columns=['bench', 'dropped']).round(4).to_markdown(index=False)}\n\n")
dump_json({"provenance": provenance(), "variants": {k: v.to_dict() for k, v in VARIANTS.items()}}, out / "summary.json"); print(out)
