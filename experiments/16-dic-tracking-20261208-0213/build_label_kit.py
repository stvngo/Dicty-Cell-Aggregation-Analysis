"""Build the offline labelling page (exp 16): label_kit.html with DIC crops from the three movies at four phases
(dense carpet, early streams, streams/aggregation, sparse), each with this run's cell detections (the rule that found
a spot is NOT shown, so labels are blind to it) and cluster outlines. Frames t-10 / t / t+10 are embedded so motion
can be judged. Crop positions avoid the exclusion masks. Also writes crops.json (crop metadata + detections) for scoring.
usage: build_label_kit.py RUN_5_1 RUN_5_2 RUN_31_2"""
import base64, io, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from dic_track import load_exclude
from dictytrack.io import load_movie
from dictytrack.run import dump_json, provenance, run_dir

PHASES = [("dense carpet", 0.08, 64), ("early streams", 0.30, 80), ("streams / aggregation", 0.55, 96), ("sparse", 0.88, 128)]
rng = np.random.default_rng(16)


def png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    runs = dict(zip(["5_1_dic", "5_2_dic", "31_2_dic"], sys.argv[1:4]))
    out = run_dir(HERE, "label_kit"); crops = []
    for m, R in runs.items():
        mv = load_movie(m); T = mv.shape[0]; ex = load_exclude(m)
        cells = pd.read_parquet(Path(R) / "cells.parquet", columns=["ID", "FRAME", "POSITION_X", "POSITION_Y"] + (["RULE"] if True else []))
        cl = pd.read_parquet(Path(R) / "clusters.parquet", columns=["FRAME", "POLY_X", "POLY_Y"])
        for phase, frac, S in PHASES:
            f = int(frac * T); got = 0; tries = 0
            while got < 2 and tries < 500:
                tries += 1
                x0, y0 = rng.integers(24, 512 - S - 24, 2)
                if ex[y0:y0 + S, x0:x0 + S].mean() > 0.02: continue
                imgs = {}
                win = np.asarray(mv[f]).astype(np.float32)[y0:y0 + S, x0:x0 + S]; lo, hi = np.percentile(win, [0.5, 99.7])
                for k, g in [("m10", f - 10), ("t", f), ("p10", f + 10)]:
                    c = np.asarray(mv[g]).astype(np.float32)[y0:y0 + S, x0:x0 + S]; l2, h2 = np.percentile(c, [0.5, 99.7])
                    imgs[k] = png(np.clip((c - l2) / max(h2 - l2, 1) * 255, 0, 255).astype(np.uint8))
                d = cells[(cells.FRAME == f) & cells.POSITION_X.between(x0 - .5, x0 + S - .5) & cells.POSITION_Y.between(y0 - .5, y0 + S - .5)]
                polys = [[[float(x - x0), float(y - y0)] for x, y in zip(r.POLY_X, r.POLY_Y)] for r in cl[cl.FRAME == f].itertuples()
                         if len(r.POLY_X) >= 3 and np.any((np.asarray(r.POLY_X) >= x0) & (np.asarray(r.POLY_X) < x0 + S) & (np.asarray(r.POLY_Y) >= y0) & (np.asarray(r.POLY_Y) < y0 + S))]
                cid = f"{m.replace('_dic', '')}-f{f}-x{x0}-y{y0}"
                crops.append({"id": cid, "movie": m, "phase": phase, "frame": f, "x0": int(x0), "y0": int(y0), "size": S, "imgs": imgs,
                              "dets": [[int(i), round(float(x - x0), 2), round(float(y - y0), 2)] for i, x, y in zip(d.ID, d.POSITION_X, d.POSITION_Y)],
                              "rules": {str(int(i)): r for i, r in zip(d.ID, d.RULE)}, "polys": polys})
                got += 1
    meta = [{k: v for k, v in c.items() if k != "imgs"} for c in crops]
    (out / "crops.json").write_text(json.dumps({"runs": runs, "crops": meta}))
    page = [{k: v for k, v in c.items() if k != "rules"} for c in crops]
    html = (HERE / "label_kit_template.html").read_text().replace("/*__CROPS__*/[]", json.dumps(page))
    (out / "label_kit.html").write_text(html)
    dump_json({"provenance": provenance(), "runs": runs, "n_crops": len(crops), "n_dets": int(sum(len(c["dets"]) for c in crops))}, out / "summary.json")
    print(out, len(crops), "crops", sum(len(c["dets"]) for c in crops), "detections")


if __name__ == "__main__":
    main()
