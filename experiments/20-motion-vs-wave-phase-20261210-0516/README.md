# 20 · Cell motion against the local cAMP wave: phase-conditioned chemotaxis, density pull, the boundary question

**Date** 2026-12-10 05:16 PST · **Host** rappel · **Code** `motion_phase.py`, `detectability_vs_phase.py`.
* **Inputs:** exp 17 tracks (`coast5_cap`), exp 19 phase field and its W = 7 directions, exp 16 clusters.
* Earlier experiments are imported, never modified.

## Problems tackled (mentor meeting, relayed 2026-12-09)
1. **The conditional probability.** Given the local wave phase, how likely is a cell to move toward the wave source?
   This is the "back-of-the-wave" question: cells should chemotax while cAMP rises and not reverse while it falls. It
   also generalises the fixed-wave-direction cosine analyses of Capture 4 to a direction that is local and changes
   over time.
2. **Local cluster / density pull vs the global wave.** The user's point: the cell / cluster split is our own choice,
   so density is used as the main measure.
3. **The boundary question** (mentor, food for thought). Is it the darkness of the wave that separates the clusters,
   or were they already separated?

## Method (`motion_phase.py`)
**Velocity.** The 5-frame displacement along an exp 17 tracklet, sampled at the patch and frame of its midpoint.
Moving means ≥ 0.5 px per 5 frames.

**Measures.**
* **A = v̂ · (−n̂).** +1 = moving against the wave's propagation, i.e. **toward the source**.
  * **Sign note:** this is opposite to the edge-features / Capture 4 convention, where cos = −1 meant toward the
    source.
* **Control:** the same, with n taken **150 frames (~37 min, > 5 periods) later** at the same patch. Steady drift
  survives that; wave-locked behaviour does not.
* **Density pull.** The gradient of exp 19's patch occupancy smoothed over ~90 µm, ĝ = toward denser. Also the
  direction to the nearest persistent exp 16 cluster.
* **Boundary question.** Local occupancy (detrended), and its rate of change, averaged by phase. Control: each patch's
  phase series shifted by a random lag.

## Results (`runs/<ts>-<movie>/motion_vs_phase.png`, `chemotaxis_vs_phase.csv`, `summary.json`)
### 1 · Chemotaxis is locked to the rising phase of the wave; no reversal behind it

Mean A (moving cells, valid phase):

| movie | samples (moving) | all | **cAMP rising** (φ < 0) | cAMP falling (φ ≥ 0) | control (direction 150 frames later) |
|---|---|---|---|---|---|
| 5_1 | 2.52 M | 0.088 | **0.121** | 0.055 | 0.072 |
| 5_2 | 2.86 M | 0.066 | **0.102** | 0.030 | 0.043 |
| 31_2 | 1.90 M | 0.062 | **0.119** | 0.004 | 0.031 |

* **Peak.** A peaks at **φ ≈ −75° to −45°** (cAMP rising, shortly before the peak), at about **0.18–0.21** in all
  three movies.
* **Directed share.** At the peak, the share of cells heading within 18° of the source is **1.5–1.6× random**.
* **Speed.** Median cell speed peaks at the same phase: +17% in 5_1 (1.45 → 1.70 µm/min), +12% in 5_2, +19% in 31_2.
* **Behind the wave** (φ > 0, falling cAMP), A drops to ~0–0.07 and stays essentially **non-negative**. The lowest
  bin is −0.02, in 31_2. Cells stop chemotaxing but do **not** turn round to follow the departing wave: the classic
  back-of-the-wave behaviour.
* **The control is not zero.** Waves keep arriving from similar directions (the aggregation centre), so part of the
  alignment is steady drift toward the centre. The same-time curve is consistently higher at the rising-phase peak
  (5_1: 0.21 vs 0.16; 31_2: 0.21 vs 0.11).
* **Over time** (phase × time map): chemotaxis is concentrated in frames ~1000–2500 (5_1, 5_2) and ~800–2300 (31_2),
  the coherent-wave period of exp 19.

### 2 · Wave guidance first, density / cluster pull later (`density_vs_wave_vs_time.csv`, `cluster_pull_vs_distance.csv`)
* **Order in time.** Motion toward the wave source peaks first: frame ~1800 (5_1), ~2000 (31_2). Motion toward
  denser areas rises later and takes over: 5_1 peaks at frame ~2800; in 31_2 it is still rising at the end (0.21).
  This happens as waves lose coherence (exp 19).
* **Waves come from denser areas** later in the movies (5_1 frames 2400–2800; 5_2 ~2000). This fits the target waves
  emitted by aggregation centres seen in exp 19.
* **By distance to the nearest persistent cluster** (whole-movie averages): the wave-source alignment exceeds the
  pull toward the nearest cluster at every distance. The cluster pull is largest closest to clusters (≤ 20 px: 0.04–0.08).
* **No clear capture radius yet.** These averages mix phases and times; a time-resolved version is needed.

### 3 · The boundary question: not settled; DIC appearance itself changes with the wave (`occupancy_vs_phase.csv`, `runs/*-detectability-*`)
* **Occupancy oscillates with the wave.** Local occupancy, and its rate of change, are strongly locked to the phase,
  well outside the shuffled-phase control.
* **But DIC detectability also changes with phase** (`detectability_vs_phase.py`):
  * detections per patch vary by 6.5–7.4% over the cycle, peaking just after the cAMP peak;
  * cell darkness varies by ~4% and SNR by 2–4%;
  * the share of weaker (temporal-rule) detections varies 14–18%.
  * Cells look slightly different in DIC depending on their cAMP state, plausibly the known brief rounding-up after a
    cAMP pulse.
* **Motion does not explain the occupancy oscillation.** Continuity predicts dρ/dt ∝ −u′(φ), where u is the movement
  toward the source. That prediction correlates only weakly with the observed occupancy change: r = 0.14 (5_1), 0.12
  (5_2), −0.32 (31_2).
* **Conclusion:** occupancy from detections cannot separate "cells redistribute with the wave" from "cells look
  different as the wave passes".
* **A cleaner test** needs measures that do not depend on detection counts:
  * distances between the same tracked cells (pairs of long tracklets) by phase;
  * the outlines of the exp 16 clusters (do gaps between neighbouring clusters open when the wave passes?);
  * the divergence of the measured cell velocities.

## Housekeeping
* `runs/*_crashed` are crashed first launches, kept:
  * `motion_phase.py` used a wrong column name in the control;
  * `detectability_vs_phase.py` matched its own run folder as the exp 20 run.
* Both are fixed; the re-runs are the timestamped folders without the suffix.

## Next
1. The boundary question with the cleaner measures above.
2. A time-resolved cluster pull vs wave, with the capture radius.
3. The mentor's test: does a cell (or cluster) that stops signalling attract its neighbours less? This needs per-cell
   oscillation amplitude over time (exp 18 / 19) and neighbour radial velocities, with phase-matched controls.
4. The relay conditional probability: P(a cell fires | its neighbours fired τ earlier).
