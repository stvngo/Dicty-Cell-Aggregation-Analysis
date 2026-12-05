"""Run the native AKT port on the exact TrackMate-replica detections and compare edge sets
with trial_5 (tracking time = reversed stack).

usage: run_akt.py <detections parquet from exp 01> [--tag name] [--set key=value ...]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack.akt import AKTParams, track  # noqa: E402
from dictytrack.io import Tracking, load_reference  # noqa: E402
from dictytrack.metrics import compare  # noqa: E402
from dictytrack.run import dump_json, provenance, run_dir  # noqa: E402

EXP = Path(__file__).resolve().parent


def load_detections_with_ref_ids(det_path: Path, ref_spots: pd.DataFrame) -> pd.DataFrame:
    det = pd.read_parquet(det_path)
    det = det[det.AREA >= 19 - 1e-6].copy()          # TrackMate spot filter (inferred: min AREA 19)
    det["REF_ID"] = -1
    dg = det.groupby("FRAME").groups
    for f, rf in ref_spots.groupby("FRAME"):
        g = det.loc[dg[f]]
        d, j = cKDTree(g[["POSITION_X", "POSITION_Y"]].to_numpy()).query(rf[["POSITION_X", "POSITION_Y"]].to_numpy())
        ok = d < 1e-6
        det.loc[g.index[j[ok]], "REF_ID"] = rf.ID.to_numpy()[ok]
    extra = det.REF_ID < 0
    det.loc[extra, "REF_ID"] = ref_spots.ID.max() + 1 + np.arange(extra.sum())
    det["ID"] = det.REF_ID.astype(np.int64)
    return det.drop(columns="REF_ID")


def edge_set_report(ref_e: pd.DataFrame, our_e: pd.DataFrame, spots: pd.DataFrame) -> dict:
    fr = spots.set_index("ID").FRAME
    R = set(zip(ref_e.SPOT_SOURCE_ID, ref_e.SPOT_TARGET_ID))
    O = set(zip(our_e.SPOT_SOURCE_ID, our_e.SPOT_TARGET_ID))
    # orientation-agnostic as well
    Ru = {tuple(sorted(e)) for e in R}; Ou = {tuple(sorted(e)) for e in O}
    out = {"ref_edges": len(R), "our_edges": len(O), "common_directed": len(R & O),
           "common_undirected": len(Ru & Ou), "edge_recall": len(Ru & Ou) / len(Ru), "edge_precision": len(Ru & Ou) / len(Ou)}
    for name, E in [("ref_only", Ru - Ou), ("ours_only", Ou - Ru)]:
        if E:
            a = np.array(list(E))
            dt = np.abs(fr.reindex(a[:, 1]).to_numpy() - fr.reindex(a[:, 0]).to_numpy())
            out[f"{name}_dt_hist"] = pd.Series(dt).value_counts().sort_index().head(10).to_dict()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("detections")
    ap.add_argument("--tag", default="akt")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--ref-spots-only", action="store_true",
                    help="drop detections absent from the reference (tests the pre-tracking spot-filter hypothesis)")
    a = ap.parse_args()
    p = AKTParams()
    for kv in a.set:
        k, v = kv.split("=")
        typ = type(getattr(p, k))
        setattr(p, k, (v.lower() == "true") if typ is bool else typ(v))
    out = run_dir(EXP, a.tag)
    log = open(out / "log.txt", "w")

    def say(*m):
        s = " ".join(str(x) for x in m)
        print(s, flush=True); log.write(s + "\n"); log.flush()

    ref = load_reference("trial_5")
    spots = load_detections_with_ref_ids(Path(a.detections), ref.spots)
    if a.ref_spots_only:
        spots = spots[spots.ID <= ref.spots.ID.max()]
    say(f"params {p.to_dict()}")
    say(f"{len(spots)} spots ({(spots.ID <= ref.spots.ID.max()).sum()} with reference IDs)")
    t0 = time.time()
    edges = track(spots, p, say)
    el = time.time() - t0
    edges.to_parquet(out / "edges.parquet"); spots.to_parquet(out / "spots.parquet")
    # TrackMate exports only spots that belong to a track
    in_track = set(edges.SPOT_SOURCE_ID) | set(edges.SPOT_TARGET_ID)
    pred = Tracking(spots[spots.ID.isin(in_track)], edges, {})
    rep = edge_set_report(ref.edges, edges, spots)
    # precision restricted to edges between reference spots (removes the effect of the
    # ~4.4k spots TrackMate dropped after/before tracking, see README)
    refids = set(ref.spots.ID)
    er = edges[edges.SPOT_SOURCE_ID.isin(refids) & edges.SPOT_TARGET_ID.isin(refids)]
    Rset = set(zip(ref.edges.SPOT_SOURCE_ID, ref.edges.SPOT_TARGET_ID))
    rep["edge_precision_refspots"] = float(np.mean([(a_, b_) in Rset for a_, b_ in zip(er.SPOT_SOURCE_ID, er.SPOT_TARGET_ID)]))
    rep["seconds"] = el
    rep["n_spots_in_tracks"] = len(pred.spots)
    rep["spots_in_tracks_equal_ref_set"] = float(len(set(pred.spots.ID) & set(ref.spots.ID)) / len(ref.spots))
    say(rep)
    m = compare(ref, pred, max_dist=0.5)
    say({k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()})
    dump_json({"provenance": provenance(), "params": p.to_dict(), "edge_sets": rep, "metrics": m}, out / "summary.json")


if __name__ == "__main__":
    main()
