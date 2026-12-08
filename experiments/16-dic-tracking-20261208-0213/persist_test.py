"""Does track persistence remove the false detections of the crowding-proof (temporal-noise) detector? (exp 16)
On 100-frame windows (dense 5_2, streaming 5_2, sparse 5_2 and 31_2, dense 5_1): detect with each variant, link with
AKT + gap closing, keep spots on tracks lasting >= 10 frames. Report spots per frame before / after, and render the
middle frame with the surviving spots (crop)."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from dic_track import DICParams, detect_cells, load_exclude
from dictytrack.akt import AKTParams, track
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir
AKT = AKTParams(allow_gap_closing=True, gap_max_distance=5.0, merge_max_distance=3.0, split_max_distance=3.0)
V = [("spatial (exp 14)", DICParams(noise="spatial")), ("temporal snr2.5 dark1.5", DICParams(noise="temporal")),
     ("temporal snr4 dark3", DICParams(noise="temporal", k_snr=4.0, k_dark=3.0))]
W = [("5_2_dic", 350), ("5_2_dic", 1850), ("5_2_dic", 3550), ("31_2_dic", 2800), ("5_1_dic", 350)]
MINLEN = 10
out = run_dir(HERE, "persist_test"); rows = []
fig, ax = plt.subplots(len(W), len(V), figsize=(4.6 * len(V), 4.7 * len(W)), dpi=85)
for i, (m, f0) in enumerate(W):
    mv = load_movie(m); ex = load_exclude(m); fm = f0 + 50
    for j, (name, p) in enumerate(V):
        sp = []
        for f in range(f0, f0 + 100):
            d = detect_cells(np.asarray(mv[f - 1:f + 2]), f, p)
            xi = np.clip(d.POSITION_X.round().astype(int), 0, 511); yi = np.clip(d.POSITION_Y.round().astype(int), 0, 511)
            sp.append(d[~ex[yi, xi]])
        sp = pd.concat(sp, ignore_index=True); sp.insert(0, "ID", np.arange(len(sp)))
        ed = track(sp[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], AKT, log=lambda *a: None)
        n = len(sp); a = sp.set_index("ID").index.get_indexer(ed.SPOT_SOURCE_ID); b = sp.set_index("ID").index.get_indexer(ed.SPOT_TARGET_ID)
        _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
        sp["TR"] = lab; span = sp.groupby("TR").FRAME.agg(lambda x: x.max() - x.min() + 1); sp["LONG"] = sp.TR.map(span) >= MINLEN
        rows.append({"movie": m, "frames": f"{f0}-{f0 + 99}", "variant": name, "spots_per_frame": len(sp) / 100,
                     "kept_per_frame_tracks>=10": sp.LONG.sum() / 100, "frac_kept": float(sp.LONG.mean())})
        print(rows[-1], flush=True)
        st = np.asarray(mv[fm]).astype(float); h = 64; cx = cy = 256; c = st[cy - h:cy + h, cx - h:cx + h]
        w = sp[(sp.FRAME == fm) & sp.POSITION_X.between(cx - h, cx + h) & sp.POSITION_Y.between(cy - h, cy + h)]
        A = ax[i, j]; A.imshow(st, cmap="gray", vmin=np.percentile(c, .5), vmax=np.percentile(c, 99.5))
        A.plot(w[w.LONG].POSITION_X, w[w.LONG].POSITION_Y, "+", color="#2bd65a", ms=6, mew=1.1)
        A.plot(w[~w.LONG].POSITION_X, w[~w.LONG].POSITION_Y, "x", color="#ff2b2b", ms=4, mew=1.0)
        A.set_xlim(cx - h, cx + h); A.set_ylim(cy + h, cy - h); A.set_xticks([]); A.set_yticks([])
        A.set_title(f"{m} f{fm} | {name}\nkept (track>=10, green) {w.LONG.sum()}, dropped (red) {(~w.LONG).sum()}", fontsize=7)
fig.tight_layout(); fig.savefig(out / "persist.png"); plt.close(fig)
df = pd.DataFrame(rows); df.to_csv(out / "persist.csv", index=False); print(df.round(3).to_string())
dump_json({"provenance": provenance(), "rows": rows}, out / "summary.json"); print(out)
