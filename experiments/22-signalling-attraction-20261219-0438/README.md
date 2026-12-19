# 22 · Does a signalling centre attract cells only while it signals?

**Date** 2026-12-19 04:38 PST · **Host** rappel · **Code** `attraction.py` (part 1), `phase_locked.py` (part 2).
* **Inputs:**
  * exp 16 cluster lineages, outlines and labels;
  * exp 18 per-cell readout;
  * exp 19 field;
  * exp 20 velocity samples;
  * exp 21 V2 validity, ring phase and helpers.
* Earlier experiments are imported, never modified.

## Problem tackled
The mentor's question (2026-12-09): check, in videos with waves, when the cAMP signal of a given cell stops, and
whether that cell then has the same or less effect on the velocities of other cells toward itself.

Exp 21 established which phases can be trusted (V2) and how to give error bars (resampling blocks or lineages).

## Part 1 · Stop / start events and continuous activity (`attraction.py`, `runs/<ts>-<movie>/`)
### Method
**Cluster signal.** Mean raw fluorescence inside each exp 16 cluster outline, minus the frame's 5th percentile. Per
lineage: divided by a running median over ±60 frames, band-passed to 4–12 min, then the Hilbert amplitude A_c.
* Noise level A95 = the 95th percentile of the same with each series permuted in time: 0.105 (5_1), 0.104 (5_2),
  0.072 (31_2).
* Lineages of at least 160 frames: 23 (5_1), 14 (5_2), 32 (31_2).

**Inflow.** For free cells 3–60 px (11–220 µm) from the cluster edge: speed × cos(velocity, toward the cluster
centroid), in µm/min.

**Events.**
* STOP = oscillating in ≥ 80% of the 80 frames before t0 and ≤ 20% of the 60 frames after.
* START = the reverse.
* Each event is compared, before vs after, with matched clusters at the same frames (area within ×2) that keep their
  state.

**Cells.** Focal cells are exp 18 tracklets of at least 200 frames. Neighbours are 6–40 px away. The predictor is
the cell's oscillation amplitude divided by the surrounding field's (exp 21 ring). Control: a pseudo-point 40 px
away in a random direction. Results are stratified by time window and field amplitude, with a bootstrap over
tracklets.

### Results
* **Events: too few to test.**
  * Stops: 1 (5_1), 2 (5_2), 6 (31_2), of which 1, 0 and 2 had matched controls.
  * Starts: 2, 2, 3, of which 1, 0 and 2 had matched controls.
  * Most long-lived clusters exist after the coherent-wave period (exp 21: no measurable wave after frame
    ~2500–2750), so clean signal-on → signal-off transitions within one lineage are rare.
* **Continuous: inconsistent.** Mean inflow vs cluster amplitude, stratified by 500-frame window and cluster size,
  falls with amplitude in 5_1, rises in 5_2 and is U-shaped in 31_2. The CIs over lineages are wide. The **average**
  inward drift toward clusters (~0.1–0.6 µm/min) does not depend clearly on whether the cluster oscillates.
* **Cells: a tight null.** Neighbours do not move toward a cell more when it oscillates more strongly than its
  surroundings.
  * The excess inflow (toward the cell minus toward the pseudo-point) is −0.02 to 0 µm/min in every quintile of
    relative activity, mostly with CIs including 0. Cell speeds are 1.5–2.5 µm/min.
  * A small, consistent negative offset (−0.002 to −0.012) is probably geometric: crowding next to a real cell,
    which the pseudo-point lacks.
  * Single cells relay the wave rather than acting as individual attractors.
* **Visual check of the cluster traces** (`attraction.png`, top row):
  * 31_2 clusters clearly oscillate early. Lineage 227 is above noise over frames ~1650–2300, then goes quiet.
  * 5_1's long-lived clusters (frames > 2300) stay mostly below noise, and their fluorescence shows step changes,
    likely from merges and area changes.

## Part 2 · Phase-locked attraction: every cycle as a small on/off test (`phase_locked.py`, `runs/<ts>-phaselocked-<movie>/`)
### Method
* **Each lineage's own phase φ_c** (Hilbert of its fluorescence; 0 = darkest = the cluster's cAMP peak). Control:
  φ_c circularly shifted per lineage.
* **Inflow vs φ_c.** Mean cos(velocity, toward the cluster) of moving neighbours at 3–20, 20–40 and 40–60 px from the
  edge, per φ_c bin.
  * Split into frames where the cluster oscillates (A_c ≥ A95) and where it is quiet.
  * Each lineage's curve is taken relative to its own mean, which removes its steady drift; then averaged over
    lineages, with a bootstrap over lineages.
* **Modulation depth** = max − min of that curve. It is positive even for noise, which is why the control matters.
* **Source test.** While the cluster oscillates, does the local wave (exp 21 V2 directions, 8 points 30 px outside
  the edge) propagate outward? Mean n · r_out: +1 = outward.

### Results

| movie | distance (px) | modulation depth, oscillating (95% CI) | shifted control | quiet | lineages |
|---|---|---|---|---|---|
| **31_2** | 3–20 | **0.21** (0.14–0.31) | 0.08 | 0.16 | 31 |
| **31_2** | 20–40 | **0.22** (0.19–0.26) | 0.07 | 0.08 | 31 |
| **31_2** | 40–60 | **0.26** (0.21–0.30) | 0.05 | 0.07 | 31 |
| 5_1 | 3–20 / 20–40 / 40–60 | 0.21 / 0.08 / 0.15 | 0.10 / 0.07 / 0.10 | 0.24 / 0.15 / 0.11 | 19–21 |
| 5_2 | 3–20 / 20–40 / 40–60 | 0.24 / 0.15 / 0.16 | 0.25 / 0.25 / 0.13 | 0.11 / 0.10 / 0.08 | 13–14 |

* **31_2: inflow toward a cluster is locked to the cluster's own cAMP cycle, but only while the cluster oscillates.**
  * `phase_locked.png` shows a smooth, sinusoidal curve at all three distances. The shifted control and the quiet
    clusters are flat.
  * Neighbours move **toward** the cluster just after its cAMP peak (φ_c ≈ 0° to +45°) and **away** at φ_c ≈ −105°,
    on the falling side of the previous cycle. This matches the weak reversal behind the wave that exp 21 found in
    31_2.
* **31_2: oscillating clusters act as wave sources.** The local wave propagates outward from them (mean n · r_out =
  **+0.28**, 861 cluster-frames).
* **5_1: suggestive only.** A similar curve shape, but the CI band overlaps the control.
* **5_2: no locking beyond the control.** Only 13–14 lineages, mostly from after the coherent waves.
* **No delay with distance is resolved.** The rising zero-crossing sits at about −50° at every distance. The
  expected relay delay over ~40 px at ~300 µm/min is ~2 frames (~28°), near the 30° bin width.

## Answer to the mentor's question, as far as these movies allow
* **Direct "stop" test: not possible here.** There are too few clean stops of signalling clusters with matched
  controls.
* **Cycle-level evidence (31_2): yes, signalling drives attraction.**
  * While a cluster oscillates and emits waves, nearby cells move toward it in step with its own pulses.
  * While it is quiet, that pulsatile, cluster-locked attraction is absent.
  * The **average** inward drift toward clusters remains when they are quiet: aggregation continues without the
    oscillation, presumably by streaming, adhesion or density.
* **The cluster's signal and the wave cannot be fully separated.** A cluster that emits the wave is its source, so
  "cells chemotax toward the wave source" (exp 20) and "cells are attracted by the cluster's pulses" are the same
  thing there.
* **Single cells: no detectable individual attraction** (< ~0.01–0.02 µm/min).

## Housekeeping
* `runs/*-phaselocked-*_crashed`: two crashed first launches, kept.
  * The run-folder lookup matched the new run's own folder.
  * Then an inline comment cut off the data-loading line.
* Both are fixed; the re-runs are the folders without the suffix.
* The `logs/phaselocked_*.log` files contain harmless pandas copy warnings.

## Next
* **Pool movies** for more cluster lineages and events: Capture 4 needs its raw wave channel (c0).
* **A finer phase resolution** (more bins, or a direct per-cycle lag fit), to resolve the delay vs distance.
* **Relay and pacemakers (exp 23).** Do the oscillating clusters that act as sources in 31_2 coincide with places
  where waves start, and with where aggregates later persist?
