"""Alternative linkers. All take a spot table (ID, FRAME, POSITION_X, POSITION_Y, ...)
and return an edge table (SPOT_SOURCE_ID, SPOT_TARGET_ID[, LINK_COST]) with the source
earlier in time, so they plug into dictytrack.metrics / intrinsic unchanged."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _frames(spots):
    T = int(spots.FRAME.max()) + 1
    g = {f: d.sort_values("ID") for f, d in spots.groupby("FRAME")}
    ids = [g[f].ID.to_numpy() if f in g else np.zeros(0, np.int64) for f in range(T)]
    xy = [g[f][["POSITION_X", "POSITION_Y"]].to_numpy() if f in g else np.zeros((0, 2)) for f in range(T)]
    return ids, xy


def laptrack_link(spots: pd.DataFrame, link_r=5.0, gap_r=5.0, gap_frames=2, merge_r: float | None = 3.0,
                  split_r: float | None = 3.0, alt_factor=1.05, alt_pct=90) -> pd.DataFrame:
    """Jaqaman LAP (laptrack): frame-to-frame + gap closing + merging/splitting, squared distances."""
    from laptrack import LapTrack
    ids, xy = _frames(spots)
    lt = LapTrack(metric="sqeuclidean", cutoff=link_r ** 2,
                  gap_closing_metric="sqeuclidean", gap_closing_cutoff=(gap_r ** 2 if gap_frames else False),
                  gap_closing_max_frame_count=max(gap_frames, 1),
                  splitting_metric="sqeuclidean", splitting_cutoff=(split_r ** 2 if split_r else False),
                  merging_metric="sqeuclidean", merging_cutoff=(merge_r ** 2 if merge_r else False),
                  alternative_cost_factor=alt_factor, alternative_cost_percentile=alt_pct,
                  alternative_cost_percentile_interpolation="higher")
    G = lt.predict(xy)
    rows = []
    for (f0, i0), (f1, i1) in G.edges():
        a, b = ((f0, i0), (f1, i1)) if f0 < f1 else ((f1, i1), (f0, i0))
        rows.append((ids[a[0]][a[1]], ids[b[0]][b[1]]))
    return pd.DataFrame(rows, columns=["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]).astype(np.int64)


def label_images_from_threshold(movie, frame_pairs, threshold=99.0):
    """Label images whose labels are the 4-connected components used by the TrackMate-replica
    detector (the KEY column 'frame_k_pi' of detect_movie output stores k)."""
    from scipy import ndimage as ndi
    st = ndi.generate_binary_structure(2, 1)
    out = []
    for m, _ in frame_pairs:
        lab, _ = ndi.label(np.asarray(movie[m]) > threshold, structure=st)
        out.append(lab.astype(np.int32))
    return np.stack(out)


def trackastra_link(imgs: np.ndarray, masks: np.ndarray, spots: pd.DataFrame, mode="greedy",
                    model_name="general_2d", device="cuda", key_col="KEY") -> pd.DataFrame:
    """Trackastra on (T,Y,X) images + label masks; masks' labels must correspond to spots via
    KEY 'frame_label_polygonindex' (frame = output frame index = mask index). Returns edges."""
    from trackastra.model import Trackastra
    model = Trackastra.from_pretrained(model_name, device=device)
    G, _ = model.track(imgs, masks, mode=mode)
    keymap = {}
    for k, i in zip(spots[key_col], spots.ID):
        f, lab, pi = k.split("_")
        if pi == "0":
            keymap[(int(f), int(lab))] = int(i)
    rows = []
    for u, v in G.edges():
        tu, lu = G.nodes[u]["time"], G.nodes[u]["label"]
        tv, lv = G.nodes[v]["time"], G.nodes[v]["label"]
        a, b = keymap.get((int(tu), int(lu))), keymap.get((int(tv), int(lv)))
        if a is None or b is None:
            continue
        rows.append((a, b) if tu < tv else (b, a))
    return pd.DataFrame(rows, columns=["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]).astype(np.int64)
