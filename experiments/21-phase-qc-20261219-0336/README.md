# 21 · Quality control of the phase field (exp 19) and of phase-conditioned chemotaxis (exp 20)

**Date** 2026-12-19 03:36 PST · **Host** rappel · **Code** `qc_lib.py`, `qc_run.py`, `save_v2.py`.
* Exp 19's own functions are imported; its module constants are overridden in memory only, and its files are
  unchanged.
* The rebuilt field reproduces exp 19 exactly: identical validity for 100% of patch-frames, and phases equal to
  ~1e-7 rad.

## Problems tackled (reviewed with the user before building on the phases, 2026-12-19)
1. **The band-pass invents oscillations.** A 4–12 min band-pass plus Hilbert transform gives a "phase" even for
   noise. Exp 19's validity (amplitude ≥ 0.05) was a guess, and it left 29–69% of the field "valid" before any wave
   exists.
2. **The per-cell check is not independent.** A cell's own pixels are part of its patch average.
3. **Exp 20 might be circular.** Each cell's phase is read from its own patch, which the cell's own motion perturbs.
4. **No uncertainty.** The effects are small, and millions of samples are strongly correlated.
5. **Untested sensitivity** to the band-pass, patch size and direction window.
6. **Unknown reporter delay.** "φ = 0 = cAMP peak" assumes Flamindo2 darkens instantly.

## Tests
* **Null 1, pure noise.** Each patch's normalised series is permuted at random in time, then band-passed. The 95th
  percentile of its amplitude (A95) is the noise level.
* **Null 2, independent patches.** Each patch's band-passed series is circularly shifted by a random lag of
  200–(T − 200) frames. This keeps every patch's oscillation and destroys all relations between patches. The 95th
  percentile of the local (3 × 3) phase agreement (R95) is the threshold.
* **V2 validity** = amplitude ≥ A95 **and** local agreement ≥ R95, with at least 5 valid neighbours.
* **Leave-one-out phase.** The complex sum over each patch's 5 × 5 neighbourhood minus its 3 × 3 core. This excludes
  the cell's patch and the neighbours that share its pixels through the 1-block smoothing.
* **Chemotaxis curves** (exp 20's velocity samples), computed four ways:
  * exp 20 as run (V1, own patch);
  * V2, own patch;
  * V2, ring phase, with a 95% CI from a **space-time block bootstrap**: units of 200 frames × 16 × 16 patches,
    169–214 units per movie;
  * null 2 phase.
* **Sensitivity:** band 3–15 min; 16 px patches; direction window W = 5 or 9.

## Results (`runs/*-qc-<movie>/`: `summary.json`, `coherence_qc.png`, `phase_maps_qc.png`, `chemotaxis_qc.png`)

| | 5_1 | 5_2 | 31_2 |
|---|---|---|---|
| noise amplitude A95 (exp 19 used 0.05) | **0.17** | **0.18** | **0.13** |
| local-agreement threshold R95 | 0.73 | 0.76 | 0.74 |
| valid area before waves (frames < 250): exp 19 → V2 (null) | 64% → **1.6%** (1.7%) | 69% → **0.8%** (0.9%) | 29% → **0.3%** (1.3%) |
| valid area, coherent period (frames 500–1500): exp 19 → V2 (null) | 99% → **87%** (1.2%) | 100% → **91%** (0.6%) | 96% → **73%** (0.8%) |
| valid area, whole movie: exp 19 → V2 | 70% → 45% | 63% → 36% | 74% → 38% |
| cell vs field phase, median: own patch / **ring** | 12° / **14°** | 11° / **12°** | 16° / **20°** |
| cell vs ring phase within ±45° | 87% | 91% | 79% |

1. **Exp 19's validity was far too loose; V2 fixes it.**
   * Pure noise reaches an amplitude of 0.13–0.18.
   * Before the waves, V2 calls ~1% of the field valid, the same as its false-positive rate on the null.
   * During the coherent period it calls 73–91% valid, against ~1% on the null.
   * Visually (`phase_maps_qc.png`): frame 150 is a speckle under exp 19's rule and blank under V2; frame 1000 is the
     same smooth wave under both.
2. **No circularity.** The ring (leave-one-out) chemotaxis curve and the own-patch curve are indistinguishable, and
   the cell vs ring phase agreement is barely worse than cell vs own patch. Exp 20's result does not come from cells
   perturbing their own phase.
3. **The phase dependence is real.** With the null 2 phase, the curve is flat: rising = falling, at the movie's
   overall drift level (5_1 0.13, 5_2 0.10, 31_2 0.09).

**Chemotaxis vs phase, final (V2, ring phase; mean cos toward the local wave source; moving cells):**

| movie | peak (phase) | peak 95% CI | rising (φ < 0) | falling (φ ≥ 0) | falling-phase CI range |
|---|---|---|---|---|---|
| 5_1 | **0.28** (−45°) | 0.26–0.30 | 0.18 | 0.08 | 0.02 to 0.12 |
| 5_2 | **0.26** (−45°) | 0.22–0.29 | 0.15 | 0.04 | −0.03 to 0.11 |
| 31_2 | **0.31** (−75°) | 0.30–0.33 | 0.17 | **−0.03** | **−0.09 to 0.05** |

* Stricter validity makes the effect **stronger**: exp 20 reported peaks of ~0.18–0.21 with V1. Noise patches had
  been diluting it.
* **Behind the wave:**
  * **31_2: weak but significant reversal.** For φ ≳ 45° the CI excludes zero, down to −0.07 to −0.08: cells drift
    slightly *with* the departing wave.
  * **5_2:** the CI includes 0, so no reversal detected.
  * **5_1:** stays positive, at the drift level.
* So "no reversal behind the wave" (exp 20) holds for 5_1 and 5_2 but not for 31_2.
* **Sensitivity** (`chemotaxis_qc.png`, middle panel): the peak stays at −45° to −75° with height 0.25–0.35 for the
  band-pass, patch size and direction window. The wider 3–15 min band shifts the peak earlier (−75°) and raises it.
* **Reporter delay** (grey lines). If Flamindo2 lags cAMP by 15 / 30 / 60 s, the true cAMP peak sits at −14° / −28° /
  −55° of measured phase. The chemotaxis peak (−45° to −75°) is then just before, or at, the true peak: still on the
  rising side for delays up to ~1 min. The published kinetics were not checked here.

**Correction to exp 19: late-movie coherence and speeds.**
* Exp 19's late singularity counts and late speeds were computed on patches that are mostly at noise level.
  * At 5_1 frame 3400, 30% of the field was valid under exp 19's rule and 3% under V2, against a null of 2%.
* What holds under V2 (`runs/*-v2-<movie>/windows_v2.csv`, hundreds of thousands of speed samples per window early):

| movie | frames 500–1250 | ~2000–2500 | coherent wave measurable until |
|---|---|---|---|
| 5_1 | 344–354 µm/min, area 0.69–0.97 | 174–191 µm/min, area 0.65–0.79 | ~frame 2750 |
| 5_2 | 320–338 µm/min, area 0.77–1.00 | 136–150 µm/min, area 0.10–0.31 | ~frame 2500 |
| 31_2 | 324–394 µm/min, area 0.58–0.89 | 172–190 µm/min, area 0.22–0.38 | ~frame 2750 |

* **Still true:** the early speed of ~320–350 µm/min, the slowing to ~150–190 µm/min, the period of 5.1–7.2 min, and
  the coherent area shrinking as aggregation proceeds.
* **Not supported:** the late "fragmenting" waves at 50–150 µm/min, and the rising singularity counts.
* **Open:** whether waves continue inside clusters below detectability, or actually stop. V2 also cannot count
  singularities: requiring neighbours to agree removes the patches next to a break point by construction. Break-up
  needs its own method (exp 25).

## For downstream experiments
* Use **V2 validity** (`runs/*-v2-<movie>/valid_v2.npz`: `valid_v2`, `ring_ok`) and the **ring phase** for
  per-cell work.
* The W = 7 directions recomputed on V2 are in `qc_lib.directions(z, valid_v2, 7)`.
* Report effect sizes with block-bootstrap CIs (`qc_lib.block_bootstrap`), not sample counts.
