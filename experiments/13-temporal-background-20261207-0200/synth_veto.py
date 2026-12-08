"""Step 3: the temporal veto against cell-level ground truth. exp 11's combined rule detects; spots whose temporal
contrast Gt (residual against the 75-min per-pixel median, in units of its lower-tail spread) is < k are vetoed before
linking. Conditions: clean, drifting texture, static texture (+specks), as in synth_eval.py."""
import math, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
E11 = HERE.parent / "11-background-relative-detection-20261207-0018"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(E11)); sys.path.insert(0, str(HERE.parent / "03-synthetic-benchmark-20261205-1552"))
from temporal_bg import TBParams, anchors_background, background_at
from relative_detect import RelParams, detect_movie_cells, lower_tail_sigma
from synth_robustness import BENCHES, KEYS, AKT
from synth_texture import texture
from textures import static_texture
from dictytrack.akt import track
from dictytrack.gt_metrics import score
from dictytrack.run import dump_json, provenance, run_dir
from pipeline import load_bench

out = run_dir(HERE, "synth_veto"); rows = []; tb = TBParams()
for b, path in BENCHES.items():
    mv, gt, _ = load_bench(path); mv = np.asarray(mv[:]).astype(np.float32)
    for cname, m in [("clean", mv), ("drifting texture6+offset30", mv + 30 + texture(mv.shape, 6.0)), ("static texture6+specks+offset30", mv + 30 + static_texture(mv.shape, 6.0)[None])]:
        movie = np.clip(np.round(m), 0, 255).astype(np.uint8)
        sp = detect_movie_cells(movie, RelParams(k_snr=1.5, k_contrast=1.0, abs_floor=40.0))
        times, stack = anchors_background(movie, tb)
        G = np.full(len(sp), np.nan)
        for f, idx in sp.groupby("FRAME").groups.items():
            r = movie[f].astype(np.float32) - background_at(f, times, stack); sig = lower_tail_sigma(r, 1.0)
            Gm = ndi.gaussian_filter(r, tb.log_radius / math.sqrt(2)); w = sp.loc[idx]
            G[sp.index.get_indexer(idx)] = Gm[np.clip(w.POSITION_Y.round().astype(int), 0, movie.shape[1] - 1), np.clip(w.POSITION_X.round().astype(int), 0, movie.shape[2] - 1)] / sig
        sp["GT"] = G
        for k in [None, 0.5, 1.0, 2.0]:
            s2 = sp if k is None else sp[sp.GT >= k]
            ed = track(s2[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], AKT, log=lambda *a: None)[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]
            m_ = score(gt, s2, ed)
            rows.append({"bench": b, "condition": cname, "detector": "exp11 combined" + ("" if k is None else f" + veto Gt>={k}"), "spots_per_frame": len(s2) / movie.shape[0], **{kk: m_[kk] for kk in KEYS}})
            print({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in rows[-1].items()}, flush=True)
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
df = pd.DataFrame(rows)
with open(out / "table.md", "w") as fh:
    for (b, c), g in df.groupby(["bench", "condition"], sort=False):
        fh.write(f"### {b} / {c}\n\n" + g.set_index("detector")[["spots_per_frame"] + KEYS].round(3).to_markdown() + "\n\n")
dump_json({"provenance": provenance()}, out / "summary.json"); print("wrote", out)
