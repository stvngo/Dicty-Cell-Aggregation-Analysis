"""Step 5: the combined rule (relative cutoffs AND the absolute floor 40) against cell-level ground truth, clean and
with realistic texture (synth_texture.texture), next to the absolute LoG and the relative rule alone."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "03-synthetic-benchmark-20261205-1552"))
from relative_detect import RelParams
from synth_robustness import BENCHES, KEYS, run
from synth_texture import texture
from dictytrack.gt_metrics import score
from dictytrack.run import dump_json, provenance, run_dir
from pipeline import load_bench

out = run_dir(HERE, "synth_combined"); rows = []
dets = [("abs", None), ("rel_snr1.5_c1", RelParams(k_snr=1.5, k_contrast=1.0)),
        ("rel_snr1.5_c1 AND floor40", RelParams(k_snr=1.5, k_contrast=1.0, abs_floor=40.0)),
        ("rel_snr1_c0.5 AND floor40", RelParams(k_snr=1.0, k_contrast=0.5, abs_floor=40.0))]
for b, path in BENCHES.items():
    mv, gt, _ = load_bench(path); mv = np.asarray(mv[:]).astype(np.float32)
    for cond, movie in [("clean", np.clip(np.round(mv), 0, 255).astype(np.uint8)),
                        ("texture6+offset30", np.clip(np.round(mv + 30 + texture(mv.shape, 6.0)), 0, 255).astype(np.uint8))]:
        for name, prm in dets:
            t0 = time.time(); sp, ed = run(movie, (name, prm)); m = score(gt, sp, ed)
            rows.append({"bench": b, "condition": cond, "detector": name, "spots_per_frame": len(sp) / movie.shape[0], **{k: m[k] for k in KEYS}})
            print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
df = pd.DataFrame(rows)
with open(out / "table.md", "w") as fh:
    for (b, c), g in df.groupby(["bench", "condition"], sort=False):
        fh.write(f"### {b} / {c}\n\n" + g.set_index("detector")[["spots_per_frame"] + KEYS].round(3).to_markdown() + "\n\n")
dump_json({"provenance": provenance()}, out / "summary.json"); print("wrote", out)
