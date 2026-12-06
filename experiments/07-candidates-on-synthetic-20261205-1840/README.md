# 07 · Candidate trackers scored against known truth (synthetic)

**Date** 2026-12-05 18:40 PST · **Code** `run_candidates.py`, `phase_table.py` · **Benchmarks** from exp 03 (`bench_early_s0`:
600 frames, dense single cells; `bench_full_s0`: 1000 frames, single cells → streams → clusters)

## Goal
Decide whether a native tracker **beats** the TrackMate pipeline. The judge is cell-level ground truth (`dictytrack/gt_metrics.py`), not agreement with TrackMate.

## Candidates
* Detectors (`dictytrack/detectors.py`):
  * TrackMate replica (threshold 99);
  * LoG (r 3 or 2.5 px, quality 3 or 5, smoothed-intensity floor 40–50);
  * watershed-split threshold (60 or 80);
  * `hybrid`: TrackMate-style components ≥ `big` px for clusters, plus LoG spots outside them.
* Linkers:
  * AKT replica (`akt`);
  * AKT replica with gap closing ≤ 5 px (`aktgap`);
  * laptrack LAP (`lap`).
* Everything runs in forward time.

## Results (`runs/20261205-182524-cands/table.md`, `runs/20261205-185417-cands/`, per-phase `phase_table_full.csv`)
**Single-cell phase** (full benchmark, first third):

| tracker | recall | spot precision | cells/spot | link acc. | lifetime followed | switches /100 links | IDF1 | vel. coverage (Δt = 5) | vel. error (Δt = 5, px/frame) |
|---|---|---|---|---|---|---|---|---|---|
| TrackMate replica | 0.441 | 0.999 | 2.58 | 0.988 | 0.335 | 1.27 | 0.279 | 0.399 | 0.071 |
| **LoG r3 q3 + aktgap** | **0.662** | 0.980 | **1.08** | **0.997** | **0.567** | **0.40** | **0.672** | **0.622** | **0.030** |
| watershed t60 + aktgap | 0.845 | 0.994 | 2.73 | 0.989 | 0.630 | 1.15 | 0.458 | 0.798 | 0.061 |

**Whole movie** (`bench_full_s0`):

| tracker | recall | spot precision | cells/spot | lifetime followed | switches /100 links | IDF1 | vel. coverage | vel. error |
|---|---|---|---|---|---|---|---|---|
| TrackMate replica | 0.616 | 0.998 | 11.7 | 0.260 | 1.97 | 0.095 | 0.553 | 0.069 |
| **A: LoG r3 q3 + aktgap** | 0.469 | 0.970 | 1.76 | 0.228 | **1.53** | **0.286** | 0.433 | **0.052** |
| **B: hybrid (big 1000) + aktgap** | **0.653** | 0.964 | 3.09 | **0.275** | 2.10 | 0.255 | **0.587** | 0.057 |
| watershed t60 + aktgap | 0.913 | 0.994 | 8.42 | 0.383 | 2.40 | 0.187 | 0.844 | 0.059 |

`bench_early_s0` (dense single cells): LoG + aktgap reaches IDF1 0.58 vs 0.25, switches 0.33 vs 1.14 per 100 links,
and velocity error 0.027 vs 0.070 px/frame.

## Conclusions
* **Detection is the bottleneck, and LoG fixes it for single cells.** The time-convolved movie spreads each cell into a
  5×5-max-filtered blob, and the threshold of 99 only catches the bright ones. LoG (r = 3) finds one spot per cell
  (1.06–1.08 cells/spot). With the AKT linker it **beats TrackMate on every single-cell metric**, except a 2% drop in spot
  precision.
* **In streams and clusters** no method keeps cell identity (IDF1 ≤ 0.3). TrackMate-style components give better
  coverage there. LoG alone loses coverage inside mounds, but the simulated mounds are saturated and textureless, unlike
  real ones (see exp 03 caveats).
* **Recommended:**
  * **A (LoG + aktgap)** for per-cell kinematics: velocities and the chemotaxis index.
  * **B (hybrid ≥ 1000 px + aktgap)** when coverage of the whole population over time matters.
  * Both beat TrackMate on IDF1 (2.7–3×), velocity error and recall in the single-cell phase. B also beats it on overall
    recall and velocity coverage. B's costs are spot precision (0.96 vs 1.00) and slightly more identity switches in
    streams (2.9 vs 2.4 per 100 links).
* **Linker choice matters much less than the detector.** Gap closing (`aktgap`) helps a little; laptrack is about equal
  with slightly fewer switches and slightly lower lifetime followed. LoG r = 2.5 over-segments: more recall, but 2–3
  switches per 100 links.

## Caveats
* One seed per benchmark.
* The synthetic movie compresses time 4× (see exp 03).
* Real-data validation is in exp 08.
