"""Run one linker on the exact trial_5 replica detections and score it.

usage: run_linker.py METHOD [--forward] [--set k=v ...] [--frames LO HI]
METHOD: akt | laptrack | trackastra
--forward: track in real movie time instead of TrackMate's reversed time (results are mapped
           back to tracking time for scoring, so every method is compared on the same footing).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.akt import AKTParams, track
from dictytrack.intrinsic import describe
from dictytrack.io import Tracking, load_movie, load_reference
from dictytrack.metrics import compare
from dictytrack.replica import N_FRAMES, edges_to_tracking_time, replica_detections, to_forward
from dictytrack.run import dump_json, provenance, run_dir

EXP = Path(__file__).resolve().parent

def parse_sets(kvs):
    out = {}
    for kv in kvs:
        k, v = kv.split("=")
        out[k] = {"true": True, "false": False, "none": None}.get(v.lower(), v)
        if isinstance(out[k], str):
            try: out[k] = int(v)
            except ValueError: out[k] = float(v)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method"); ap.add_argument("--forward", action="store_true")
    ap.add_argument("--set", nargs="*", default=[]); ap.add_argument("--frames", nargs=2, type=int)
    ap.add_argument("--tag", default=None); ap.add_argument("--mode", default="greedy")
    a = ap.parse_args()
    kw = parse_sets(a.set)
    tag = a.tag or f"{a.method}_{'fwd' if a.forward else 'rev'}" + "".join(f"_{k}{v}" for k, v in kw.items())
    out = run_dir(EXP, tag)
    spots = replica_detections()
    if a.frames:
        spots = spots[(spots.FRAME >= a.frames[0]) & (spots.FRAME < a.frames[1])]
    work = to_forward(spots) if a.forward else spots
    t0 = time.time()
    if a.method == "akt":
        edges = track(work, AKTParams(**{"allow_gap_closing": False, "merge_max_distance": 3.0,
                                          "split_max_distance": 3.0, **kw}), print)
    elif a.method == "laptrack":
        from dictytrack.linkers import laptrack_link
        edges = laptrack_link(work, **kw)
    elif a.method == "trackastra":
        from dictytrack.linkers import label_images_from_threshold, trackastra_link
        mov = load_movie("timeconvol")
        f0, f1 = int(work.FRAME.min()), int(work.FRAME.max()) + 1
        # work frame f -> movie index: tracking time f -> 3999-f ; forward time f -> f
        pairs = [((N_FRAMES - 1 - f) if not a.forward else f, f) for f in range(f0, f1)]
        imgs = np.stack([np.asarray(mov[m]) for m, _ in pairs]).astype(np.float32)
        masks = label_images_from_threshold(mov, pairs)
        # keep only labels of spots that pass the AREA filter (others -> background)
        keep = {(int(k.split('_')[0]) - f0, int(k.split('_')[1])) for k in work.KEY}
        for i in range(len(masks)):
            labs = np.unique(masks[i]); labs = labs[labs > 0]
            bad = [l for l in labs if (i, int(l)) not in keep]
            if bad: masks[i][np.isin(masks[i], bad)] = 0
        w2 = work.copy(); w2["KEY"] = [f"{int(k.split('_')[0]) - f0}_{k.split('_')[1]}_{k.split('_')[2]}" for k in w2.KEY]
        edges = trackastra_link(imgs, masks, w2, mode=a.mode)
    else:
        raise SystemExit(f"unknown method {a.method}")
    el = time.time() - t0
    if a.forward:
        edges = edges_to_tracking_time(edges)
    edges.to_parquet(out / "edges.parquet"); spots.to_parquet(out / "spots.parquet")
    linked = set(edges.SPOT_SOURCE_ID) | set(edges.SPOT_TARGET_ID)
    pred = Tracking(spots[spots.ID.isin(linked)], edges, {})
    ref = load_reference("trial_5")
    if a.frames:
        lo, hi = a.frames
        rs = ref.spots[(ref.spots.FRAME >= lo) & (ref.spots.FRAME < hi)]
        ref = Tracking(rs, ref.edges[ref.edges.SPOT_SOURCE_ID.isin(rs.ID) & ref.edges.SPOT_TARGET_ID.isin(rs.ID)], {})
    m = compare(ref, pred, max_dist=0.5)
    intr = describe(spots, edges)
    res = {"provenance": provenance(), "method": a.method, "forward": a.forward, "params": kw, "seconds": el,
           "agreement_with_trackmate": m, "intrinsic": intr}
    dump_json(res, out / "summary.json")
    keys = ["LNK_P", "LNK_R", "LNK_F1", "MERGE_F1", "SPLIT_F1", "IDF1_tracklet"]
    print(json.dumps({"tag": tag, "sec": round(el), **{k: round(m[k], 4) for k in keys},
                      **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in intr.items()}}))

if __name__ == "__main__":
    main()
