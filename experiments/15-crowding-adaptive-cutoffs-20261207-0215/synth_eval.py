"""Calibrate rho on the synthetic benchmarks (clean + exp 11 drifting texture): recover dense-phase recall without
giving back the textured-background precision. Compared with absolute LoG and exp 11's strict combined rule."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
E11 = HERE.parent / "11-background-relative-detection-20261207-0018"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(E11)); sys.path.insert(0, str(HERE.parent / "03-synthetic-benchmark-20261205-1552"))
from crowding import CrowdParams, detect_movie
from relative_detect import RelParams
from synth_robustness import BENCHES, KEYS, run, AKT
from synth_texture import texture
from dictytrack.akt import track
from dictytrack.gt_metrics import score
from dictytrack.run import dump_json, provenance, run_dir
from pipeline import load_bench

out = run_dir(HERE, "synth_strictcrowd"); rows = []
for b, path in BENCHES.items():
    mv, gt, _ = load_bench(path); mv = np.asarray(mv[:]).astype(np.float32)
    for cname, m in [("clean", mv), ("drifting texture6+offset30", mv + 30 + texture(mv.shape, 6.0))]:
        movie = np.clip(np.round(m), 0, 255).astype(np.uint8)
        dets = [("abs (Tracker A)", "abs", None), ("exp11 strict combined", "rel", RelParams(k_snr=1.5, k_contrast=1.0, abs_floor=40.0))] + \
               [(f"crowding(strict) rho={r}", "crowd", CrowdParams(rho=r, crowd_from="strict")) for r in (3, 4, 5, 6, 8)]
        for name, kind, prm in dets:
            t0 = time.time()
            if kind == "crowd":
                sp = detect_movie(movie, prm)
                ed = track(sp[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], AKT, log=lambda *a: None)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]
                frac_crowded = float((sp.RULE == "crowded").mean())
            else:
                sp, ed = run(movie, (kind, prm)); frac_crowded = np.nan
            m_ = score(gt, sp, ed)
            rows.append({"bench": b, "condition": cname, "detector": name, "spots_per_frame": len(sp) / movie.shape[0], "frac_from_crowded_rule": frac_crowded,
                         "seconds": time.time() - t0, **{k: m_[k] for k in KEYS}})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
df = pd.DataFrame(rows)
with open(out / "table.md", "w") as fh:
    for (b, c), g in df.groupby(["bench", "condition"], sort=False):
        fh.write(f"### {b} / {c}\n\n" + g.set_index("detector")[["spots_per_frame", "frac_from_crowded_rule"] + KEYS].round(3).to_markdown() + "\n\n")
dump_json({"provenance": provenance()}, out / "summary.json"); print("wrote", out)
