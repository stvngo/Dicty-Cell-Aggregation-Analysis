"""Step 3: the failure mode the plain offset/drift test (synth_robustness.py) did not reproduce.

Finding of step 2: adding +30 grey levels or a 5_2-like drift to the synthetic movies barely hurt the ABSOLUTE LoG
detector, because LoG responds to curvature and the simulator's background is smooth. On real movies the problem is
background TEXTURE: noise passed through the "time convolution" (5x5 max + 51-frame box, exp 03 fit) becomes slowly
drifting bumps that LoG picks up and the linker follows for hundreds of frames.

Here that texture is added explicitly: Gaussian noise -> 5x5 max filter -> centred 51-frame box -> rescaled to a
target standard deviation (default 6 grey levels ~ real 31_2 background noise level sigma 4-10), plus a +30 offset
(31_2-like raised background). Detectors: absolute LoG (floor 40) vs relative LoG at several cutoffs.
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "03-synthetic-benchmark-20261205-1552"))
from relative_detect import RelParams
from synth_robustness import BENCHES, KEYS, run
from dictytrack.gt_metrics import score
from dictytrack.run import dump_json, provenance, run_dir
from pipeline import load_bench


def texture(shape, std, seed=0):
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, shape).astype(np.float32)
    n = ndi.maximum_filter(n, size=(1, 5, 5))
    n = ndi.uniform_filter1d(n, size=51, axis=0, mode="nearest")
    n -= n.mean(); n *= std / n.std()
    return n


def main():
    out = run_dir(HERE, "synth_texture"); logf = open(out / "log.txt", "w")
    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    dets = [("abs", None)] + [(f"rel_snr{k}_c{c}", RelParams(k_snr=k, k_contrast=c)) for k, c in
                              [(0.5, 0.0), (0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (1.5, 1.0), (2.0, 1.5)]]
    rows = []
    for b, path in BENCHES.items():
        mv, gt, _ = load_bench(path); mv = np.asarray(mv[:]).astype(np.float32)
        for std in [6.0]:
            pm = np.clip(np.round(mv + 30 + texture(mv.shape, std)), 0, 255).astype(np.uint8)
            for name, prm in dets:
                t0 = time.time(); sp, ed = run(pm, (name, prm)); m = score(gt, sp, ed)
                rows.append({"bench": b, "perturb": f"texture{std:g}+offset30", "detector": name, "spots_per_frame": len(sp) / pm.shape[0],
                             "seconds": time.time() - t0, **{k: m[k] for k in KEYS}})
                log(rows[-1]); pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    df = pd.DataFrame(rows)
    with open(out / "table.md", "w") as fh:
        for b, g in df.groupby("bench", sort=False):
            fh.write(f"### {b}\n\n" + g.set_index(["perturb", "detector"])[["spots_per_frame"] + KEYS].round(3).to_markdown() + "\n\n")
    dump_json({"provenance": provenance()}, out / "summary.json")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
