"""Track filters scored against cell-level ground truth (exp 03 benchmarks + exp 11's realistic background texture).

For each detector (absolute LoG = Tracker A; relative LoG at exp 11's balanced setting), track, then REMOVE whole
tracks by each filter and re-score with dictytrack.gt_metrics. Flags (stationary) are scored as removals here only to
measure what they would cost; in production they are flags, not deletions.
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
E11 = HERE.parent / "11-background-relative-detection-20261207-0018"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(E11)); sys.path.insert(0, str(HERE.parent / "03-synthetic-benchmark-20261205-1552"))
from relative_detect import RelParams
from synth_robustness import BENCHES, KEYS, run
from synth_texture import texture
from track_filters import track_table
from dictytrack.gt_metrics import score
from dictytrack.run import dump_json, provenance, run_dir
from pipeline import load_bench


def apply(sp, ed, keep_tracks, member):
    keep_ids = set(member[member.TRACK.isin(keep_tracks)].ID)
    return sp[sp.ID.isin(keep_ids)], ed[ed.SPOT_SOURCE_ID.isin(keep_ids) & ed.SPOT_TARGET_ID.isin(keep_ids)]


def main():
    out = run_dir(HERE, "synth_filters"); logf = open(out / "log.txt", "w")
    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    rows = []
    for b, path in BENCHES.items():
        mv, gt, _ = load_bench(path); mv = np.asarray(mv[:]).astype(np.float32)
        for cond, movie in [("clean", np.clip(np.round(mv), 0, 255).astype(np.uint8)),
                            ("texture6+offset30", np.clip(np.round(mv + 30 + texture(mv.shape, 6.0)), 0, 255).astype(np.uint8))]:
            for det in [("abs", None), ("rel_snr1_c0.5", RelParams(k_snr=1.0, k_contrast=0.5))]:
                sp, ed = run(movie, det)
                vcols = ["QUALITY"] + (["SNR"] if "SNR" in sp else [])
                t, member = track_table(sp, ed, vcols)
                q10 = float(np.nanpercentile(t.mean_QUALITY, 10))
                filters = {"none": t.index, "min duration 5": t.index[t.dur >= 5], "min duration 10": t.index[t.dur >= 10],
                           "min duration 20": t.index[t.dur >= 20], f"mean LoG quality >= p10": t.index[t.mean_QUALITY >= q10],
                           "drop stationary (flag cost)": t.index[~t.stationary],
                           "duration 10 + quality p10": t.index[(t.dur >= 10) & (t.mean_QUALITY >= q10)]}
                for fname, keep in filters.items():
                    s2, e2 = apply(sp, ed, keep, member) if fname != "none" else (sp[sp.ID.isin(member.ID)], ed)
                    m = score(gt, s2, e2)
                    rows.append({"bench": b, "condition": cond, "detector": det[0], "filter": fname, "tracks_kept": len(keep) / max(len(t), 1),
                                 "spots_kept": len(s2) / max(len(member), 1), **{k: m[k] for k in KEYS}})
                    log({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()})
                pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    df = pd.DataFrame(rows)
    with open(out / "table.md", "w") as fh:
        for (b, c, d), g in df.groupby(["bench", "condition", "detector"], sort=False):
            fh.write(f"### {b} / {c} / {d}\n\n" + g.set_index("filter")[["tracks_kept", "spots_kept"] + KEYS].round(3).to_markdown() + "\n\n")
    dump_json({"provenance": provenance()}, out / "summary.json"); log(f"wrote {out}")


if __name__ == "__main__":
    main()
