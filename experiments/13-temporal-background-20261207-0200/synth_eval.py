"""Temporal-background detection against cell-level ground truth (exp 03 benchmarks) under three backgrounds:
clean, drifting texture (exp 11: noise through the 51-frame kernel), and STATIC texture (a fixed noise pattern plus
fixed bright specks -- the stationary-texture case the simulator lacked). Compared with absolute LoG and exp 11's
combined rule."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
E11 = HERE.parent / "11-background-relative-detection-20261207-0018"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(E11)); sys.path.insert(0, str(HERE.parent / "03-synthetic-benchmark-20261205-1552"))
from temporal_bg import TBParams, detect_movie
from relative_detect import RelParams
from synth_robustness import BENCHES, KEYS, run, AKT
from synth_texture import texture
from dictytrack.akt import track
from dictytrack.gt_metrics import score
from dictytrack.run import dump_json, provenance, run_dir
from pipeline import load_bench

from textures import static_texture  # noqa: E402

out = run_dir(HERE, "synth"); rows = []
for b, path in BENCHES.items():
    mv, gt, _ = load_bench(path); mv = np.asarray(mv[:]).astype(np.float32)
    conds = [("clean", mv), ("drifting texture6+offset30", mv + 30 + texture(mv.shape, 6.0)),
             ("static texture6+specks+offset30", mv + 30 + static_texture(mv.shape, 6.0)[None])]
    for cname, m in conds:
        movie = np.clip(np.round(m), 0, 255).astype(np.uint8)
        dets = [("abs (Tracker A)", "abs", None), ("exp11 combined", "rel", RelParams(k_snr=1.5, k_contrast=1.0, abs_floor=40.0)),
                ("temporal bg W301", "tb", TBParams(window=301)), ("temporal bg W301 + floor40", "tb", TBParams(window=301, abs_floor=40.0))]
        for name, kind, prm in dets:
            t0 = time.time()
            if kind == "tb":
                sp = detect_movie(movie, prm, log=lambda *a: None)
                ed = track(sp[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], AKT, log=lambda *a: None)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]
            else:
                sp, ed = run(movie, (kind, prm))
            m_ = score(gt, sp, ed)
            rows.append({"bench": b, "condition": cname, "detector": name, "spots_per_frame": len(sp) / movie.shape[0], "seconds": time.time() - t0, **{k: m_[k] for k in KEYS}})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
df = pd.DataFrame(rows)
with open(out / "table.md", "w") as fh:
    for (b, c), g in df.groupby(["bench", "condition"], sort=False):
        fh.write(f"### {b} / {c}\n\n" + g.set_index("detector")[["spots_per_frame"] + KEYS].round(3).to_markdown() + "\n\n")
dump_json({"provenance": provenance()}, out / "summary.json"); print("wrote", out)
