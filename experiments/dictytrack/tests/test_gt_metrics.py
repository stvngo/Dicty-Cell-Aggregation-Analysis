"""Hand-made cases for dictytrack.gt_metrics (cell-level scoring against ground truth)."""
import math

import numpy as np
import pandas as pd
import pytest

from dictytrack.gt_metrics import GTParams, assign_cells, score


def _gt(cells: dict, n_neigh=None):
    """cells: {cell_id: [(frame, x, y), ...]}"""
    rows = [(c, f, x, y) for c, tr in cells.items() for f, x, y in tr]
    gt = pd.DataFrame(rows, columns=["CELL_ID", "FRAME", "X_OBS", "Y_OBS"])
    gt["X"], gt["Y"] = gt.X_OBS, gt.Y_OBS
    gt["N_NEIGH"] = 0 if n_neigh is None else n_neigh
    gt["PEAK_SOLO"] = 150.0
    return gt


def _spots(rows):
    """rows: [(id, frame, x, y[, area])]"""
    cols = ["ID", "FRAME", "POSITION_X", "POSITION_Y"] + (["AREA"] if len(rows[0]) == 5 else [])
    return pd.DataFrame(rows, columns=cols)


def _edges(pairs):
    return pd.DataFrame(pairs, columns=["SPOT_SOURCE_ID", "SPOT_TARGET_ID"]).astype(np.int64)


def two_movers(T=6):
    return {0: [(t, 10.0 + t, 10.0) for t in range(T)], 1: [(t, 50.0, 50.0 + 0.5 * t) for t in range(T)]}


def perfect_tracking(cells):
    spots, edges, sid = [], [], {}
    k = 0
    for c, tr in cells.items():
        for f, x, y in tr:
            sid[(c, f)] = k; spots.append((k, f, x, y)); k += 1
        for (f0, _, _), (f1, _, _) in zip(tr[:-1], tr[1:]):
            edges.append((sid[(c, f0)], sid[(c, f1)]))
    return _spots(spots), _edges(edges), sid


def test_perfect():
    cells = two_movers()
    s, e, _ = perfect_tracking(cells)
    r = score(_gt(cells), s, e)
    for k in ["DET_recall", "DET_precision", "LNK_acc", "LNK_follow_all", "EDGE_P", "FOLLOW_tracklet", "IDF1_tracklet",
              "FOLLOW_tree"]:
        assert r[k] == pytest.approx(1.0), k
    assert r["SWITCH_per100_tracklet"] == 0
    assert r["VEL1_err_med"] == pytest.approx(0.0, abs=1e-12)
    assert r["VEL5_err_med"] == pytest.approx(0.0, abs=1e-12)
    assert r["VEL1_cov"] == pytest.approx(10 / 12)           # the last frame has no t+1
    assert r["VEL5_cov"] == pytest.approx(2 / 12)            # only t=0 has t+5 for both cells
    assert r["cells_per_spot"] == 1


def test_merge_into_cluster_spot_and_split():
    # A at (10,10), B at (14,10); frames 2-3 seen as ONE cluster spot (12,10) with AREA 50
    cells = {0: [(t, 10.0, 10.0) for t in range(6)], 1: [(t, 14.0, 10.0) for t in range(6)]}
    sp = [(0, 0, 10, 10), (1, 1, 10, 10), (2, 0, 14, 10), (3, 1, 14, 10),
          (4, 2, 12, 10, ), (5, 3, 12, 10),
          (6, 4, 10, 10), (7, 5, 10, 10), (8, 4, 14, 10), (9, 5, 14, 10)]
    s = pd.DataFrame(sp, columns=["ID", "FRAME", "POSITION_X", "POSITION_Y"])
    s["AREA"] = [20, 20, 20, 20, 50, 50, 20, 20, 20, 20]
    e = _edges([(0, 1), (2, 3), (1, 4), (3, 4), (4, 5), (5, 6), (5, 8), (6, 7), (8, 9)])
    r = score(_gt(cells), s, e)
    assert r["DET_recall"] == 1 and r["DET_precision"] == 1
    assert r["LNK_acc"] == 1                                   # cluster links count as following both cells
    assert r["EDGE_P"] == 1
    assert r["cells_per_spot"] == pytest.approx(12 / 10)
    assert r["FOLLOW_tree"] == 1
    assert r["FOLLOW_tracklet"] == pytest.approx(4 / 12)       # tracklets cut at the merge and the split
    assert r["IDF1_tracklet"] == pytest.approx(2 * 4 / (12 + 10))


def test_identity_swap():
    cells = {0: [(t, 10.0 + t, 10.0) for t in range(6)], 1: [(t, 10.0 + t, 13.0) for t in range(6)]}
    s, _, sid = perfect_tracking(cells)
    pairs = []
    for t in range(5):
        if t == 2:
            pairs += [(sid[(0, 2)], sid[(1, 3)]), (sid[(1, 2)], sid[(0, 3)])]
        else:
            pairs += [(sid[(0, t)], sid[(0, t + 1)]), (sid[(1, t)], sid[(1, t + 1)])]
    r = score(_gt(cells), s, _edges(pairs), GTParams(r_match=1.0))
    assert r["LNK_acc"] == pytest.approx(8 / 10)
    assert r["EDGE_P"] == pytest.approx(8 / 10)
    assert r["FOLLOW_tracklet"] == pytest.approx(0.5)
    assert r["SWITCH_per100_tracklet"] == pytest.approx(20.0)


def test_missing_detection_and_gap_closing():
    cells = {0: [(t, 10.0 + t, 10.0) for t in range(5)]}
    s = _spots([(0, 0, 10, 10), (1, 1, 11, 10), (3, 3, 13, 10), (4, 4, 14, 10)])
    with_gap = score(_gt(cells), s, _edges([(0, 1), (1, 3), (3, 4)]))
    assert with_gap["DET_recall"] == pytest.approx(4 / 5)
    assert with_gap["LNK_acc"] == 1 and with_gap["LNK_n_pairs"] == 2
    assert with_gap["LNK_acc_gap"] == 1 and with_gap["LNK_n_gap_pairs"] == 1
    assert with_gap["LNK_follow_all"] == pytest.approx(2 / 4)
    assert with_gap["FOLLOW_tracklet"] == pytest.approx(4 / 5)
    no_gap = score(_gt(cells), s, _edges([(0, 1), (3, 4)]))
    assert no_gap["LNK_acc_gap"] == 0
    assert no_gap["FOLLOW_tracklet"] == pytest.approx(2 / 5)


def test_false_positive_spot_and_crowding_split():
    cells = two_movers()
    s, e, _ = perfect_tracking(cells)
    s = pd.concat([s, _spots([(99, 0, 300.0, 300.0)])], ignore_index=True)
    gt = _gt(cells)
    gt.loc[gt.CELL_ID == 1, "N_NEIGH"] = 2                      # call cell 1 "clustered"
    gt.loc[gt.CELL_ID == 1, "PEAK_SOLO"] = 50.0                 # and dim
    r = score(gt, s, e)
    assert r["DET_precision"] == pytest.approx(12 / 13)
    assert r["frac_clustered"] == pytest.approx(0.5) and r["frac_dim"] == pytest.approx(0.5)
    assert r["DET_recall_clustered"] == 1 and r["LNK_acc_isolated"] == 1


def test_coverage_uses_spot_area():
    gt = _gt({0: [(0, 10.0, 10.0)]})
    no_area = _spots([(0, 0, 15.0, 10.0)])
    a, tp = assign_cells(gt, no_area)
    assert a[0] == -1 and not tp[0]
    big = _spots([(0, 0, 15.0, 10.0, 200.0)])                 # R_eff = sqrt(200/pi)+1.5 = 9.48
    a, tp = assign_cells(gt, big)
    assert a[0] == 0 and tp[0]
    # nearest in units of R_eff: a small spot 1 px away (1/3.96) beats the big one 5 px away (5/9.48) ...
    both = _spots([(0, 0, 15.0, 10.0, 200.0), (1, 0, 9.0, 10.0, 19.0)])
    a, _ = assign_cells(gt, both)
    assert a[0] == 1
    # ... but not when it is 2.5 px away (2.5/3.96 > 5/9.48)
    both = _spots([(0, 0, 15.0, 10.0, 200.0), (1, 0, 7.5, 10.0, 19.0)])
    a, _ = assign_cells(gt, both)
    assert a[0] == 0


def test_velocity_error():
    cells = {0: [(t, 10.0 + t, 10.0) for t in range(8)]}
    s, e, _ = perfect_tracking(cells)
    s.loc[s.FRAME == 1, "POSITION_X"] += 1.0                   # one bad position
    r = score(_gt(cells), s, e)
    assert r["VEL1_cov"] == pytest.approx(7 / 8)
    # 7 lag-1 velocities: 0->1 too fast by 1, 1->2 too slow by 1, the other 5 exact
    assert r["VEL1_err_med"] == pytest.approx(0.0)
    assert r["VEL5_err_med"] == pytest.approx(0.0)              # starts at t=0,1,2: t=1 off by 0.2
    r5 = score(_gt(cells), s, e, frames=(1, 8))
    assert r5["VEL5_err_med"] == pytest.approx(0.1)             # t=1 (0.2) and t=2 (0.0) -> median 0.1
    assert math.isfinite(r5["VEL5_speed_ratio_med"])
