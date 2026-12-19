# 24 · The boundary question: does the dark wave separate the clusters, or were they already separated?

**Date** 2026-12-19 05:28 PST · **Host** rappel · **Code** `boundary.py`, `boundary_extra.py`.
* **Inputs:**
  * exp 16 cluster outlines and labels;
  * exp 20 velocity samples;
  * exp 21 V2 field, ring phase and directions;
  * exp 22 per-cluster phase.
* Earlier experiments are imported, never modified.

## Problem tackled
**The mentor's food for thought,** from when tracking on the fluorescence movies failed: is the darkness of the wave
what separates the clusters, or are they truly separated already?

**Exp 20 could not answer this from occupancy,** because DIC detectability itself oscillates with the cAMP phase
(~7%). So this experiment uses only measures that do not depend on detection counts:
* **A. Optical vs physical, per cluster over its own cAMP cycle.** Inside the DIC outline:
  * the fraction of pixels that are bright in raw fluorescence (> local background + 3 × pixel noise);
  * the number of separate bright fragments (≥ 4 px);
  * the DIC area relative to its running median.

  Oscillating clusters only, lineage-balanced, bootstrap over lineages; control: shifted phase.
* **B1. Neighbour separation rate (strain).** For pairs of cells 6–30 px apart in the same frame, (v_j − v_i) · ê in
  µm/min, from their measured velocities.
  * Plotted vs the leave-one-out ring phase at the pair midpoint, split by orientation to the propagation direction:
    along (|cos| > 0.7) or across (< 0.3).
  * Control: per-patch shifted phase. 95% CI from a space-time block bootstrap.
* **B2. Gaps between neighbouring persistent clusters.**
  * The minimum distance between their outlines, and its rate of change over 5 frames, vs the ring phase at the gap.
  * The phase at gap-opening and gap-closing events.
  * 95% CI by bootstrap over cluster pairs.

## Results (`runs/<ts>-<movie>/`: `boundary.png`, `boundary_extra.png`, `example_cluster_peak_vs_trough.png`, `summary.json`, `boundary_extra.json`)
### A · In fluorescence, clusters partly vanish at their cAMP peak: an optical separation

| movie | oscillating lineages | bright fraction: swing over the cycle (95% CI) / control | minimum at | bright fragments: swing / control | DIC area: swing / control |
|---|---|---|---|---|---|
| 5_1 | 22 | **0.040** (0.030–0.052) / 0.004 | +15° | **0.26** (0.15–0.38) / 0.07 | 0.11 / 0.06 |
| 5_2 | 14 | **0.015** (0.009–0.024) / 0.006 | +15° | 0.10 / 0.15 (n.s.) | 0.13 / 0.06 |
| 31_2 | 31 | **0.056** (0.050–0.066) / 0.006 | −15° | **0.25** (0.16–0.44) / 0.05 | 0.13 / 0.05 |

* **The fluorescent part of a cluster shrinks and fragments at its cAMP peak.** Bright fraction is lowest and fragment
  count highest at the cluster's phase ≈ 0.
* **Average** clusters are mostly bright: 92–98% of DIC pixels, 1.1–1.4 fragments.
* **Individual clusters swing much more.**
  * 31_2 lineage 483 drops to ~0.80 bright at its peak, against ~0.95 at the trough.
  * In `example_cluster_peak_vs_trough.png`: at frame 1906 (cAMP peak) only the bright core of cluster 483 is visible
    in fluorescence and its arms are dark (0.81 bright, 3 fragments). At frame 1921 (trough, 15 frames later) the
    arms are bright again (0.97, 1 fragment). The DIC shape is about the same in both.
* **A thresholded fluorescence image therefore sees a cluster split into pieces and re-join every cycle** (~6–7
  min), while the cells stay in place. This is a plausible reason why tracking on the fluorescence movies failed.
* **The DIC area also oscillates** (±~6%; largest at −45° to −75°, smallest at +45° to +105°). This is a real change
  in DIC appearance or size, with different timing from the fluorescence darkening. It matches exp 20's finding that
  DIC detectability changes with phase.

### B1 · The wave moves neighbouring cells apart and back together, but does not leave lasting gaps
Separation rate of neighbouring cells (µm/min; + = moving apart):

| movie | pairs along the wave: max (phase) / min (phase) | across the wave: swing | shifted control: swing (along) | all pairs: swing |
|---|---|---|---|---|
| 5_1 | +0.10 (−105°) / −0.11 (−15°) | 0.05 | 0.06 | **0.14** (control 0.05) |
| 5_2 | +0.14 (−105°) / −0.14 (−15°) | 0.06 | 0.14 | **0.19** (control 0.14) |
| 31_2 | +0.13 (−105°) / −0.14 (−15°) | 0.09 | 0.12 | **0.20** (control 0.08) |

* **Pairs lined up with the wave stretch on the rising phase (max at −105°) and compress just before the cAMP peak (min at −15°).** Pairs across the wave
  change little, and the control has no cycle: only a constant offset, the net convergence of aggregation.
* **Mechanism: a kinematic consequence of relay plus phase-locked chemotaxis** (exps 20 and 23).
  * The upstream cell fires first and starts moving toward the source first, so the pair stretches.
  * When the downstream cell reaches its own chemotactic peak, it catches up, and the pair compresses.
  * The result is a density wave travelling with the cAMP wave.
* **The stretching and compression roughly cancel over a cycle,** leaving the slow net convergence. The wave does not
  open lasting gaps.

### B2 · Gaps between clusters: inconclusive
* The mean curves have the same shape as B1: gaps widen on the rising phase (+2 to +5 µm/min) and narrow after the
  peak (−3 to −7 µm/min).
* **But the swing is not distinguishable from the shifted control,** with bootstrap over cluster pairs:
  * real 7–10 µm/min (95% CI 5–17);
  * control 5–22 µm/min (CI overlapping; fewer pairs have a valid shifted phase).
* Outline-to-outline distances are noisy (contour jitter), and only 59–157 cluster pairs have enough data.
* Gap-opening and closing events: 0–3 per movie, too few for a test.

## Answer to the mentor's question
1. **Mostly the darkness, optically.** In fluorescence, the outer parts of clusters go dark at their cAMP peak, so the
   clusters look smaller and split into separate pieces, then re-join half a cycle later. In DIC the cluster stays one
   object.
2. **Physically, the wave makes cells "breathe" but does not separate them.**
   * Neighbouring cells along the wave move apart ahead of the cAMP peak and back together at it (~±0.1 µm/min, a
      travelling density wave).
   * There is no lasting separation per cycle; the net trend is convergence.
   * Whether gaps between whole clusters breathe with the wave could not be resolved here.
3. **So the separations between real clusters are not made by the wave;** what the dark wave makes is the appearance
   of separation in fluorescence. This also explains why DIC is the better channel for tracking (exp 16–17).

## Housekeeping and limits
* The cluster phase comes from the cluster's own fluorescence (exp 22). The "optical" result therefore compares a
  cluster's fluorescence with itself across its cycle. The control (shifted phase) and the DIC comparison guard
  against a trivial result.
* The `logs/` contain harmless pandas warnings.

## Next
* **Exp 25, why the wave breaks up.** It needs a dedicated break-point method, because V2 excludes the patches next to
  break points (exp 21).
* **B2 with more cluster pairs:** pooled movies, or Capture 4 once its raw wave channel (c0) is available.
