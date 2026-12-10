# 19 · A local cAMP-wave phase field: phase, speed, direction and coherence

**Date** 2026-12-10 04:58 PST · **Host** rappel
* **Code:** `wave_field.py`; `speed_refine.py` (noise-bias correction); `dir_check.py`; `figures.py`; `speed_time.py`;
  `render_phase.py`.
* **Inputs:**
  * exp 16 detections, clusters and masks;
  * exp 17 tracks (`coast5_cap`);
  * exp 18 per-cell readout;
  * the raw fluorescence.
* Earlier experiments are imported, never modified.

## Problems tackled
1. **A phase of the system** (mentor). Define where each place is in the cAMP cycle, via a Hilbert transform, so that
   waves become phase isolines. This gives wave speed and direction, and conditional probabilities (exp 20).
2. **Wave coherence** (mentor). Does the wave keep a uniform shape, or does it break into separate pieces as clusters
   form?
3. **Why not the RF-DETR / YOLO wave masks or a plain per-pixel Hilbert transform?**
   * In a fluorescence frame, "the cells here went dark" (cAMP high) looks the same as "there are no cells here".
     Once aggregation opens gaps, the masks start labelling the background as wave.
   * A fixed pixel also changes occupant during the 20–30 min the Hilbert transform needs: cells move about one cell
     width per period.
   * So the measure must be **local** and use **only pixels where DIC shows cells**.

## Method (`wave_field.py`)
1. **Occupancy per frame from DIC.** Discs of radius 3 px around every cell detection, plus cluster pixels, minus the
   dish-edge and organism masks.
2. **Fluorescence per frame.** 0.7 px smoothing, minus the local background (20th percentile, ~36 px).
3. **Patch mean over occupied pixels only.** 8 px blocks (30 µm), smoothed over about one block. A patch counts as
   occupied when its occupied fraction is ≥ 0.08, i.e. at least about one cell.
4. **Per patch:**
   * R = mean / running median over ±60 frames;
   * x = −(R − 1), so that up = darker = cAMP high;
   * gaps of ≤ 10 frames bridged;
   * band-pass for periods of 4–12 min;
   * Hilbert transform → z = A·e^{iφ}.
   * **Convention: φ = 0 at the cAMP peak; φ < 0 while cAMP rises (the wave front arriving); φ > 0 while it falls.**
5. **Validity.** Occupied, no long gap, and oscillation amplitude A ≥ 0.05.
6. **Wave vector from the complex field, without unwrapping:**
   * ∇φ = Im(z̄ ∇z) / |z|², and ω = Im(z̄ ∂z/∂t) / |z|²;
   * propagation direction n = −∇φ / |∇φ|;
   * speed = ω / |∇φ|.
7. **Coherence per frame:**
   * oscillating area;
   * global and local (3 × 3) phase synchrony (Kuramoto order);
   * phase singularities (2 × 2 loops winding by ±2π: spiral cores or wave breaks);
   * direction coherence.

## Checks
**Speed: the first estimate was biased low, now corrected** (`speed_refine.py`).
* The per-patch speed was ~2× below an independent estimate from cross-correlation lags between patches 4 blocks
  apart (no phase used).
* Cause: phase noise inflates |∇φ|.
* Fix: average the gradient **vector** over W × W patches before taking its magnitude.
* Ratio of matched phase speed to cross-correlation speed:

| W (patches) | 1 | 3 | 5 | **7** (~210 µm) |
|---|---|---|---|---|
| 5_1 | 0.55 | 0.69 | 0.81 | **0.88** |
| 5_2 | 0.60 | 0.73 | 0.87 | **0.93** |
| 31_2 | 0.50 | 0.66 | 0.83 | **0.92** |

**Direction** (`dir_check.py`): cosine between the cross-correlation and the W = 7 phase-gradient directions.
* Median 0.975 (5_1), 0.970 (5_2), 0.943 (31_2).
* Only 2–7% of estimates point the opposite way.

**Per-cell vs patch phase** (exp 18 cell signal along exp 17 tracklets ≥ 200 frames).

| movie | median phase difference | share within ±45° |
|---|---|---|
| 5_1 | 15.5° | 82% |
| 5_2 | 16.0° | 80% |
| 31_2 | 21.5° | 73% |

**W = 7 is used downstream** (`speed_refined.npz`: `speed_W7`, `dir_x_W7`, `dir_y_W7`).

The checks figure (`checks.png`) and the speed panel of `coherence_vs_time.png` show the uncorrected W = 1 values. The
corrected time course is `speed_vs_time_W7.png`, with numbers in `windows.csv`.

## Results (`windows.csv`, `coherence_vs_time.png`, `phase_maps.png`, `videos/<movie>_phase.mp4`)

| movie | frames | wave speed (µm/min) | period (min) | oscillating area | singularities / 1000 patches | direction coherence |
|---|---|---|---|---|---|---|
| 5_1 | 500–1000 | **329** | 6.4 | 0.98 | 0.0 | 0.36 |
| 5_1 | 1000–1500 | 322 | 6.8 | 1.00 | 0.0 | 0.41 |
| 5_1 | 2000–2500 | 175 | 5.5 | 0.84 | 1.1 | 0.58 |
| 5_1 | 3000–3500 | 66 | 6.3 | 0.32 | **15.1** | 0.40 |
| 5_2 | 500–1000 | **323** | 6.7 | 1.00 | 0.0 | 0.38 |
| 5_2 | 2000–2500 | 142 | 5.6 | 0.48 | 11.5 | 0.32 |
| 5_2 | 3500–4000 | 149 | 6.4 | 0.25 | **38.4** | 0.11 |
| 31_2 | 500–1000 | **324** | 6.0 | 0.97 | 0.0 | 0.32 |
| 31_2 | 2000–2500 | 168 | 6.9 | 0.76 | 4.4 | 0.06 |

* **Speed.** Waves run at **~320–330 µm/min** early in aggregation in all three movies, then slow to ~140–175 µm/min
  as aggregation proceeds.
  * Late values come from scattered fragments and are less reliable.
  * The period stays at 5.5–7.3 min.
  * Wavelength ≈ speed × period ≈ 2 mm early, about the width of the 1.9 mm field of view. That is why exp 18 saw
    nearly the whole field dark at once.
* **Coherence over time** (the mentor's question, as a measurement):
  * From about frame 500 to 1500–2000 there are essentially **no phase singularities**, and local synchrony is ≥ 0.99:
    one coherent wave.
  * As clusters and streams form, singularities rise (5_1: 0 → 15 per 1000 patches; 5_2: 0 → 38), and the
    measurable area shrinks to 25–50% of the field.
  * Direction coherence falls (5_2: 0.54 → 0.11). The wave breaks into local pieces around the aggregates.
* **Wave geometry** (`phase_maps.png`, phase videos).
  * Near-planar waves sweep across the field early: 5_1 frame 1168 shows one smooth phase slope with aligned arrows.
  * Later, **target waves** radiate from aggregation centres. In 5_2 frame 1600, concentric rings sit exactly where
    the fluorescent streams converge.
  * Then the field fragments.
* **Before the waves start** (frames ≲ 300) the field has no organised oscillation: the measured "phase" there is
  mostly noise.

## Limits
* The wavelength is about the field size, so wave sources are often outside the view, and direction estimates average
  over ~210 µm.
* Late in each movie, most of the field has no cells (gaps) or only dense clusters. The phase there is undefined
  (grey) by design, not "dark".
* The early-contrast problem (exp 17) reduces DIC detections in the first few hundred frames, and so the occupied area,
  before the waves start.
* The Capture 4 RF-DETR masks could cross-check speed and direction in its good window (frames ~260–1100), but this
  needs Capture 4's raw wave channel (c0), which is not on rappel.
