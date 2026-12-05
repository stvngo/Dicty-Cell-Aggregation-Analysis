# 02 · Advanced Kalman Tracker replica

**Date** 2026-12-05 15:40 PST · **Host** rappel · **Code** `dictytrack/akt.py`, `run_akt.py`, `inspect_merges.py`, `screenshots.py`

## Goal
Reproduce TrackMate's **Advanced Kalman Tracker** links for trial_5 from exp 01's exact detections, in native Python.
The logged settings were: initial search radius 5, Kalman search radius 5, max frame gap 30.

## What I did
Ported `AdvancedKalmanTracker` = `KalmanTracker` + `SegmentTracker` from `trackmate-sc/TrackMate@bce6e7c`. The algorithm
is described at the top of `akt.py`. Then I iterated on the differences, comparing edge sets by spot ID. Detections carry
the reference spot IDs, so LAP row/column order (and hence tie-breaking) follows TrackMate's.

| step | change | edge recall | edge precision* | merges (P / R) | splits F1 | tracklet IDF1 |
|---|---|---|---|---|---|---|
| a | port with TrackMate defaults (gap/merge/split ≤ 15 px) | 0.99940 | 0.9806 | 0.02 / 0.95 | 0.002 | 0.654 |
| b | gap/merge/split ≤ 5 px | 0.99940 | 0.9913 | 0.20 / 0.95 | 0.03 | 0.916 |
| c | **zero distance costs `Double.MIN_NORMAL`** (SquareDistCostFunction) and the LAP is solved on costs/alt | 0.99994 | | | | |
| d | gap closing off, merge/split ≤ 5 | 0.99994 | 0.9991 | 0.17 / 0.96 | 0.03 | 0.958 |
| **e** | **gap closing off, merge/split ≤ 3 px** | **0.99994** | **0.99996** | **0.87 / 0.96** | **1.00** | **0.9965** |

\* From step d on, precision is computed on edges whose endpoints are both reference spots. This leaves out the ~4.4k
spots TrackMate dropped (exp 01). Full sweep: `logs/akt_*.log`, and `runs/*/summary.json` in each run.

**Best replica: `AKTParams(kalman_radius=5, initial_radius=5, max_frame_gap=30, allow_gap_closing=False,
merge_max_distance=3, split_max_distance=3)`** (run `20261205-154632-sw_m3`).
* 35 of 551,198 reference edges are missing and 23 extra edges link reference spots.
* 62 merge nodes (TrackMate: 56) and 3 splits (TrackMate: 3).
* About 30 s per run, single process.

## Findings
* **Inferred TrackMate settings for trial_5:** gap closing *off*. Merging and splitting *on*, at about 3 px (2.5 gives
  merge R = 0.71; 3.5 gives merge P = 0.63). No feature penalties: every reference segment-stage link costs exactly d².
  Spot filter AREA ≥ 19. The 5.5k reference links that span more than 1 frame all come from *Kalman coasting*, not from
  gap closing.
* **Kalman `nOcclusion` is never reset** (TrackMate behaviour, ported as is). A filter that misses 31 frames in total over
  its lifetime is dropped, even if those misses were spread out.
* **Ties matter.** Many objects in the time-convolved movie are exactly static, with identical centroids in consecutive
  frames. With cost 0, the "link" and "no link" options tie. TrackMate avoids the tie by using `MIN_NORMAL` as the cost.
  Before fixing this (step c), whole static tracks went unlinked.

## What didn't work
* Matching TrackMate's default 15 px distances: the alternative cost (90th percentile) is then about 200 px², so thousands
  of merges and splits are accepted.
* Tracking only the reference spot set (`--ref-spots-only`) wasn't enough. Some reference links pass through the removed
  spots, so the replica must run on *all* detections.

## Remaining differences (screenshots in `runs/20261205-154632-sw_m3/screens/`)
* `full_f*.png`: TrackMate and replica spots coincide everywhere.
* `disagree_*`: the remaining cases are tie-breaks and track-end cases inside dense clusters. TrackMate's LAPJV and
  SciPy's matching pick different optima when costs tie.
* **Visible in the full frames:** the threshold-99 detector misses many dimmer cells entirely. This limits the reference
  itself, and it is the target of the "beat it" experiments.
