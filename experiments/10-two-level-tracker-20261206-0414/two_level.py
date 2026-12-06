"""Two-level tracker: clusters as single contour objects (TrackMate-style) + individual cells outside them,
with explicit cell <-> cluster JOIN / LEAVE events.

Level 1 (clusters): connected components of img > thr (4-conn) with >= cluster_min_area pixels. Each is ONE
object: contour + centroid computed exactly like TrackMate's thresholding detector (ImageJ outline ->
2 px interpolation -> Douglas-Peucker -> rounding; dictytrack.trackmate_detector). Clusters are linked
frame to frame by mask overlap (overlap / smaller area >= overlap_min), which yields MERGE (in >= 2) and
SPLIT (out >= 2) events naturally. Persistent CLUSTER_IDs: a child inherits the ID of its largest parent;
the other parents are recorded as absorbed (CLUSTER_MERGE); extra children of a split get new IDs
(CLUSTER_SPLIT).
Level 2 (cells): LoG blobs (r 3 px; exp 07 "Tracker A") that are NOT inside a cluster mask dilated by
mask_margin px; linked with the AKT port + gap closing (dictytrack.akt).
Events: every cell-track end is classified JOIN (reaches a cluster within join_dist px in frames t..t+L),
EXIT_FOV, MOVIE_END or LOST; every start is LEAVE (emerges from a cluster), ENTER_FOV, MOVIE_START or APPEAR.
Cluster events: CLUSTER_BIRTH / CLUSTER_DEATH / CLUSTER_MERGE / CLUSTER_SPLIT.
All in forward (real) time, pixel coordinates with pixel centres at integers.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dictytrack import detectors as D  # noqa: E402
from dictytrack import trackmate_detector as td  # noqa: E402
from dictytrack.akt import AKTParams, track  # noqa: E402

ST4 = ndi.generate_binary_structure(2, 1)


@dataclass
class TwoLevelParams:
    threshold: float = 99.0          # cluster segmentation threshold (as TrackMate trial_5)
    cluster_min_area: int = 300      # px; components at least this big are clusters (one object)
    mask_margin: int = 2             # px; LoG cells closer than this to a cluster are dropped
    log_radius: float = 3.0
    log_quality: float = 3.0
    log_floor: float = 40.0
    overlap_min: float = 0.2         # cluster link if overlap / smaller area >= this
    join_dist: float = 4.0           # px from a cluster mask that counts as touching it
    join_lookahead: int = 3          # frames after a track end (before a start) to look for the cluster
    persist_frames: int = 20         # cluster lineages lasting fewer frames are flagged transient
    fov_margin: float = 3.0          # px from the image border that counts as leaving / entering the field
    akt_gap_max_distance: float = 5.0
    akt_merge_split_distance: float = 3.0

    def to_dict(self):
        return asdict(self)


# ------------------------------------------------------------------ detection (one frame)
def tm_polygon(comp: np.ndarray, x_off: int, y_off: int):
    """TrackMate-identical simplified contour of one component: (X, Y, area, cx, cy)."""
    polys = td.mask_to_polygons(comp)
    if not polys:
        return None
    xs, ys = max(polys, key=lambda p: len(p[0]))
    xs = [v + x_off for v in xs]; ys = [v + y_off for v in ys]
    ix_, iy_ = td.interpolated_polygon(xs, ys)
    fx, fy = td.douglas_peucker(ix_, iy_)
    if len(fx) < 3:
        return None
    ix, iy = td.float_roi_int_polygon(fx, fy)
    X, Y = ix.astype(float) - 0.5, iy.astype(float) - 0.5
    a = td.signed_area(X, Y)
    if a == 0:
        return None
    cx, cy = td.centroid(X, Y)
    return X, Y, abs(a), cx, cy


def detect_frame(img: np.ndarray, frame: int, p: TwoLevelParams):
    lab, n = ndi.label(img > p.threshold, structure=ST4)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    big = np.nonzero(sizes >= p.cluster_min_area)[0]
    big = big[big > 0]
    lut = np.zeros(n + 1, np.uint16)
    lut[big] = np.arange(1, len(big) + 1)
    cl = lut[lab]
    rows = []
    objs = ndi.find_objects(lab)
    for k, l in enumerate(big, start=1):
        sl = objs[l - 1]
        comp = lab[sl] == l
        poly = tm_polygon(comp, sl[1].start, sl[0].start)
        ys, xs = np.nonzero(comp)
        px, py = xs.mean() + sl[1].start, ys.mean() + sl[0].start
        if poly is None:
            X = Y = np.zeros(0); area, cx, cy = float(sizes[l]), px, py
        else:
            X, Y, area, cx, cy = poly
        rows.append((frame, k, cx, cy, area, int(sizes[l]), float(img[sl][comp].mean()), X.astype(np.float32), Y.astype(np.float32)))
    clusters = pd.DataFrame(rows, columns=["FRAME", "CL", "POSITION_X", "POSITION_Y", "AREA", "N_PIXELS",
                                           "MEAN_INTENSITY", "POLY_X", "POLY_Y"])
    excl = cl > 0
    if p.mask_margin > 0 and len(big):
        excl = ndi.binary_dilation(excl, structure=ST4, iterations=p.mask_margin)
    cells = D.log_blobs(img, frame, p.log_radius, p.log_quality, p.log_floor)
    if len(cells):
        xi = np.clip(np.round(cells.POSITION_X).astype(int), 0, img.shape[1] - 1)
        yi = np.clip(np.round(cells.POSITION_Y).astype(int), 0, img.shape[0] - 1)
        cells = cells[~excl[yi, xi]].reset_index(drop=True)
    return cl, clusters, cells


def _worker(args):
    img, frame, p = args
    return detect_frame(img, frame, p)


def detect_movie(movie, p: TwoLevelParams, n_jobs: int = 16, log=print):
    from concurrent.futures import ProcessPoolExecutor
    T = movie.shape[0]
    t0 = time.time()
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_worker, ((np.asarray(movie[f]), f, p) for f in range(T)), chunksize=4))
    labels = np.stack([r[0] for r in res])
    clusters = pd.concat([r[1] for r in res], ignore_index=True)
    cells = pd.concat([r[2] for r in res], ignore_index=True)
    cells.insert(0, "ID", np.arange(len(cells), dtype=np.int64))
    cells["RADIUS"] = p.log_radius
    log(f"  detect: {len(clusters)} cluster objects, {len(cells)} cell spots in {time.time() - t0:.0f}s")
    return labels, clusters, cells


# ------------------------------------------------------------------ level 1: cluster linking + lineage
def link_clusters(labels: np.ndarray, clusters: pd.DataFrame, p: TwoLevelParams):
    """Overlap links between consecutive frames; returns (clusters with NODE/CLUSTER_ID, cluster_edges, events)."""
    clusters = clusters.sort_values(["FRAME", "CL"]).reset_index(drop=True)
    clusters["NODE"] = np.arange(len(clusters))
    node_of = {(f, c): n for f, c, n in zip(clusters.FRAME, clusters.CL, clusters.NODE)}
    npix = clusters.N_PIXELS.to_numpy()
    src, dst, ov = [], [], []
    T = labels.shape[0]
    for f in range(T - 1):
        a, b = labels[f], labels[f + 1]
        m = (a > 0) & (b > 0)
        if not m.any():
            continue
        u, c = np.unique(a[m].astype(np.int64) * 65536 + b[m], return_counts=True)
        for (la, lb), cnt in zip(zip(u // 65536, u % 65536), c):
            na, nb = node_of[(f, int(la))], node_of[(f + 1, int(lb))]
            if cnt / min(npix[na], npix[nb]) >= p.overlap_min:
                src.append(na); dst.append(nb); ov.append(int(cnt))
    edges = pd.DataFrame({"SRC_NODE": src, "DST_NODE": dst, "OVERLAP": ov})
    parents = edges.groupby("DST_NODE").SRC_NODE.apply(list).to_dict()
    children = edges.groupby("SRC_NODE").DST_NODE.apply(list).to_dict()
    heir = {s: max(ch, key=lambda n: npix[n]) for s, ch in children.items()}  # each parent's ID goes to its largest child
    cid = np.full(len(clusters), -1, np.int64)
    events = []
    nxt = 0
    frame = clusters.FRAME.to_numpy()
    for n in range(len(clusters)):  # nodes are sorted by frame
        par = parents.get(n, [])
        claim = [q for q in par if heir.get(q) == n]
        if claim:
            keep = max(claim, key=lambda q: npix[q])
            cid[n] = cid[keep]
            for q in claim:
                if q != keep:
                    events.append(("CLUSTER_MERGE", int(frame[n]), int(cid[q]), int(cid[n]), np.nan))
        else:
            cid[n] = nxt; nxt += 1
            if par:
                for q in par:
                    events.append(("CLUSTER_SPLIT", int(frame[n]), int(cid[q]), int(cid[n]), np.nan))
            else:
                events.append(("CLUSTER_BIRTH", int(frame[n]), -1, int(cid[n]), np.nan))
        if n not in children and frame[n] < T - 1:
            events.append(("CLUSTER_DEATH", int(frame[n]), int(cid[n]), -1, np.nan))
    clusters["CLUSTER_ID"] = cid
    ev = pd.DataFrame(events, columns=["EVENT", "FRAME", "FROM", "TO", "DIST"])
    return clusters, edges, ev


# ------------------------------------------------------------------ level 2: cells + join/leave events
def track_cells(cells: pd.DataFrame, p: TwoLevelParams, log=print) -> pd.DataFrame:
    prm = AKTParams(allow_gap_closing=True, gap_max_distance=p.akt_gap_max_distance,
                    merge_max_distance=p.akt_merge_split_distance, split_max_distance=p.akt_merge_split_distance)
    t0 = time.time()
    e = track(cells[["ID", "FRAME", "POSITION_X", "POSITION_Y", "RADIUS"]], prm, log=lambda *a: None)
    log(f"  cell linking: {len(e)} links in {time.time() - t0:.0f}s")
    return e[["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]]


def _nearest_cluster(lab: np.ndarray, x: float, y: float, r: float):
    """(label, distance) of the nearest cluster pixel within r px of (x, y), else (0, inf)."""
    H, W = lab.shape
    R = int(math.ceil(r)) + 1
    xi, yi = int(round(x)), int(round(y))
    x0, x1, y0, y1 = max(xi - R, 0), min(xi + R + 1, W), max(yi - R, 0), min(yi + R + 1, H)
    sub = lab[y0:y1, x0:x1]
    ys, xs = np.nonzero(sub)
    if len(xs) == 0:
        return 0, math.inf
    d = np.hypot(xs + x0 - x, ys + y0 - y)
    k = int(np.argmin(d))
    return (int(sub[ys[k], xs[k]]), float(d[k])) if d[k] <= r else (0, math.inf)


def cell_events(cells, cell_edges, labels, clusters, p: TwoLevelParams):
    T, H, W = labels.shape
    idx = pd.Index(cells.ID)
    a, b = idx.get_indexer(cell_edges.SPOT_SOURCE_ID), idx.get_indexer(cell_edges.SPOT_TARGET_ID)
    n = len(idx)
    _, comp = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    cells = cells.assign(CELL_TRACK_ID=comp)
    linked = np.zeros(n, bool); linked[a] = True; linked[b] = True
    outdeg = np.bincount(a, minlength=n); indeg = np.bincount(b, minlength=n)
    cid_of = {(f, c): i for f, c, i in zip(clusters.FRAME, clusters.CL, clusters.CLUSTER_ID)}
    X, Y, F, TR = cells.POSITION_X.to_numpy(), cells.POSITION_Y.to_numpy(), cells.FRAME.to_numpy(), comp
    rows = []

    def near_border(i):
        return min(X[i], Y[i], W - 1 - X[i], H - 1 - Y[i]) <= p.fov_margin

    for i in np.nonzero(linked & (outdeg == 0))[0]:          # track ends
        ev = None
        for k in range(0, p.join_lookahead + 1):
            f = F[i] + k
            if f >= T:
                break
            l, d = _nearest_cluster(labels[f], X[i], Y[i], p.join_dist + p.mask_margin)
            if l:
                ev = ("JOIN", int(f), int(TR[i]), int(cid_of[(f, l)]), d); break
        if ev is None:
            ev = ("MOVIE_END" if F[i] >= T - 1 - p.join_lookahead else "EXIT_FOV" if near_border(i) else "LOST",
                  int(F[i]), int(TR[i]), -1, np.nan)
        rows.append((*ev, int(cells.ID.iat[i])))
    for i in np.nonzero(linked & (indeg == 0))[0]:            # track starts
        ev = None
        for k in range(0, p.join_lookahead + 1):
            f = F[i] - k
            if f < 0:
                break
            l, d = _nearest_cluster(labels[f], X[i], Y[i], p.join_dist + p.mask_margin)
            if l:
                ev = ("LEAVE", int(F[i]), int(cid_of[(f, l)]), int(TR[i]), d); break
        if ev is None:
            ev = ("MOVIE_START" if F[i] <= p.join_lookahead else "ENTER_FOV" if near_border(i) else "APPEAR",
                  int(F[i]), -1, int(TR[i]), np.nan)
        rows.append((*ev, int(cells.ID.iat[i])))
    ev = pd.DataFrame(rows, columns=["EVENT", "FRAME", "FROM", "TO", "DIST", "CELL_SPOT_ID"])
    return cells, ev


# ------------------------------------------------------------------ full pipeline
def run(movie, p: TwoLevelParams, n_jobs: int = 16, log=print) -> dict:
    labels, clusters, cells = detect_movie(movie, p, n_jobs, log)
    clusters, cl_edges, cl_ev = link_clusters(labels, clusters, p)
    log(f"  clusters: {clusters.CLUSTER_ID.nunique()} lineages, {len(cl_edges)} overlap links")
    cell_edges = track_cells(cells, p, log)
    cells, c_ev = cell_events(cells, cell_edges, labels, clusters, p)
    events = pd.concat([cl_ev.assign(CELL_SPOT_ID=-1), c_ev], ignore_index=True).sort_values(["FRAME", "EVENT"])
    # persistence: a cluster lineage that exists for < persist_frames frames is flagged transient
    span = clusters.groupby("CLUSTER_ID").FRAME.agg(lambda f: f.max() - f.min() + 1)
    persistent = set(span[span >= p.persist_frames].index)
    clusters["PERSISTENT"] = clusters.CLUSTER_ID.isin(persistent)
    cl_side = np.where(events.EVENT == "JOIN", events.TO, np.where(events.EVENT == "LEAVE", events.FROM,
                       np.where(events.EVENT.str.startswith("CLUSTER"), np.maximum(events.FROM, events.TO), -1)))
    events["CLUSTER_PERSISTENT"] = [bool(c in persistent) if c >= 0 else None for c in cl_side]
    log("  events: " + ", ".join(f"{k} {v}" for k, v in events.EVENT.value_counts().items()))
    return {"labels": labels, "clusters": clusters, "cluster_edges": cl_edges, "cells": cells,
            "cell_edges": cell_edges, "events": events.reset_index(drop=True)}


def as_spot_graph(res: dict, join_edges: bool = False):
    """Single (spots, edges) graph for scoring: cell spots + one spot per cluster object (AREA = pixels),
    cell links + cluster overlap links (+ optionally JOIN/LEAVE links between cell and cluster spots)."""
    cells, cl = res["cells"], res["clusters"]
    off = int(cells.ID.max()) + 1 if len(cells) else 0
    cs = pd.DataFrame({"ID": cl.NODE.to_numpy() + off, "FRAME": cl.FRAME, "POSITION_X": cl.POSITION_X,
                       "POSITION_Y": cl.POSITION_Y, "AREA": cl.N_PIXELS.astype(float)})
    sp = pd.concat([cells[["ID", "FRAME", "POSITION_X", "POSITION_Y"]].assign(AREA=np.pi * 9.0), cs], ignore_index=True)
    sp = sp.astype({"ID": np.int64, "FRAME": np.int64, "POSITION_X": float, "POSITION_Y": float, "AREA": float})
    ce = res["cluster_edges"]
    ed = [res["cell_edges"], pd.DataFrame({"SPOT_SOURCE_ID": ce.SRC_NODE + off, "SPOT_TARGET_ID": ce.DST_NODE + off})]
    if join_edges:
        node = {(f, i): n for f, i, n in zip(cl.FRAME, cl.CLUSTER_ID, cl.NODE)}
        ev = res["events"]
        j = ev[ev.EVENT == "JOIN"]
        ed.append(pd.DataFrame({"SPOT_SOURCE_ID": j.CELL_SPOT_ID.to_numpy(),
                                "SPOT_TARGET_ID": [node[(f, c)] + off for f, c in zip(j.FRAME, j.TO)]}))
        l = ev[ev.EVENT == "LEAVE"]
        # LEAVE frame is the cell's first frame; link from the cluster object in the previous available frame
        src = []
        for f, c in zip(l.FRAME, l.FROM):
            k = next((node[(g, c)] for g in range(f - 1, f - 1 - 10, -1) if (g, c) in node), None)
            src.append(-1 if k is None else k + off)
        lk = pd.DataFrame({"SPOT_SOURCE_ID": src, "SPOT_TARGET_ID": l.CELL_SPOT_ID.to_numpy()})
        ed.append(lk[lk.SPOT_SOURCE_ID >= 0])
    edges = pd.concat(ed, ignore_index=True).astype(np.int64)
    # metrics expect source earlier in time
    fr = sp.set_index("ID").FRAME
    swap = fr.reindex(edges.SPOT_SOURCE_ID).to_numpy() > fr.reindex(edges.SPOT_TARGET_ID).to_numpy()
    edges.loc[swap, ["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]] = edges.loc[swap, ["SPOT_TARGET_ID", "SPOT_SOURCE_ID"]].to_numpy()
    return sp, edges


def save(res: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    cl = res["clusters"].copy()
    cl["POLY_X"] = cl.POLY_X.apply(lambda a: np.asarray(a, np.float32).tolist())
    cl["POLY_Y"] = cl.POLY_Y.apply(lambda a: np.asarray(a, np.float32).tolist())
    cl.to_parquet(out / "clusters.parquet")
    res["cluster_edges"].to_parquet(out / "cluster_edges.parquet")
    res["cells"].to_parquet(out / "cells.parquet")
    res["cell_edges"].to_parquet(out / "cell_edges.parquet")
    res["events"].to_parquet(out / "events.parquet")
