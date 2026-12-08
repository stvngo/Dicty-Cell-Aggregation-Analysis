# 18 · cAMP readout per tracked cell: raw fluorescence sampled at DIC cell positions

**Date** 2026-12-08 14:50 PST · **Host** rappel · **Code** `register.py`, `readout.py`, `normalize.py`. Exp 16's
detections and exp 17's linking are imported, never modified.

## Problem tackled
* **The time-convolved fluorescence averages over 13 minutes, so it cannot show individual cAMP pulses.** The
  tracks now come from the DIC channel (exp 16/17).
* **The user's idea (2026-12-08).** Overlay the DIC and the original fluorescence movie, use each frame's pixel
  intensities from the original at the DIC cell positions (same frame, same pixel mapping), and classify each cell as
  dark or light.
* **The reporter.** Flamindo2 goes dark when intracellular cAMP is high, so "dark" = signalling.
* **The aim.** A cAMP time series for every tracked cell: firing times and wave phase. This makes possible the
  wave-conditioned chemotaxis analysis suggested at the mentor meeting.

## 1 · Registration (`register.py`, `runs/*-register-*`)
**Space.** Phase correlation between the background-subtracted fluorescence and exp 14's DIC darkness map (10-frame
means) at 8 times per movie: **zero shift in every sample.** A few late, low-signal frames of 31_2 and 5_1 show ±1 px.

**Time.** The correlation of the two images peaks at **lag 0 (or ±1 frame)** in every sample. Fluorescence-bright
cells sit on DIC-dark cells (correlation 0.5–0.78).

**Frames.** The stacks have the same frame count and size (5_1 / 5_2: 4000, 31_2: 2964; 512×512). The pixel mapping
is the identity.

## 2 · Readout per detection (`readout.py`, `runs/*-readout-<movie>/readout.parquet`)
For every exp 16 DIC detection:
1. Take the raw fluorescence frame with the same index, with light smoothing (0.7 px).
2. Average over a disc of radius 2.5 px at the detection.
3. Subtract the local background (20th percentile in ~36 px windows); the result is S.
4. NOISE = the frame's background pixel spread / √(disc area).

* **The raw fluorescence is weak:** a camera offset of ~1,000 counts, with cells 30–130 counts above it.
* **But the disc signal is clear:** median S / NOISE = **18.0** (5_1), **22.0** (5_2), **14.3** (31_2).
* All 6.1–6.8 M detections per movie take 35–49 s.

## 3 · Per-cell normalisation, dark calls, validation (`normalize.py`, `runs/*-normalize-<movie>-smooth5/`)
**Tracks.** Exp 17's chosen linking, `coast5_cap`, as tracklets (one-in/one-out chains). Tracklets of at least 60
frames with median S ≥ 3 × NOISE are used: 71–81% of all detections.

**Normalisation.** Baseline F0 = running median of S over ±60 frames (±15 min) along the tracklet; R = S / F0,
averaged over 5 frames (75 s, well below the ~3-minute half-period).

**Dark call.** R < 1 − 3 × (noise of R) and R < 0.85.

| movie | tracklets used | long tracklets (≥ 200 fr) that are periodic | median period | fraction-dark oscillation (p95 − p5) | "dark" in the quiet frames 0–250 |
|---|---|---|---|---|---|
| 5_1 | 33,828 | **1,506 / 1,547 (97%)** | **7.5 min** | 0.22 | 20% |
| 5_2 | 38,597 | **725 / 750 (97%)** | **6.5 min** | 0.21 | 24% |
| 31_2 | 23,657 | **2,028 / 2,072 (98%)** | **7.75 min** | 0.19 | 13% |

Without the 5-frame averaging (`runs/*-normalize-<movie>` without `-smooth5`; first pass, on `coast5` tracks), 81–88%
of long tracklets were periodic, with medians of 6.0–7.25 min.

**Validation** (`validation.png`, `map_f*.png`).
* **Synchronised population oscillation.** The fraction of cells below their own baseline oscillates in step across
  the field. In 5_1 this runs from frame ~300 to ~1800 with a ~25-frame (~6–7 min) period, then fades; 5_2 and 31_2
  are similar. Independent per-cell noise could not do this.
* **The period is the cAMP signalling period.** The autocorrelation of almost every long tracklet peaks at 6–8 min,
  the known period of *Dictyostelium* cAMP relay in early aggregation.
* **Dark cells form travelling bands.**
  * 5_2, frame 1612: the dark cells fill the lower half of the field while the upper half is light.
  * 5_2, frames 311 → 319: the dark region at the top-right and the edges matches the darker region of the raw
    fluorescence, and has moved 8 frames later.
  * 5_1, frames 477 vs 485 (first pass), half a period apart: 55% vs 19% dark.

## Limits and recommendation
* **The binary per-cell call has a high background rate.** Even before the waves start, 13–24% of cells are called
  dark, and averaging over 5 frames barely lowers it. So it is not frame noise. Likely causes:
  * neighbours' light mixing into the disc in the dense carpet;
  * cells moving relative to the disc;
  * cells pulsing on their own before the field synchronises.
* **Recommendation:** for wave-conditioned analyses, use the continuous R and the per-cell oscillation phase (e.g.
  Hilbert transform of the detrended R) rather than the yes/no call.
* **Not covered:**
  * clusters (only cells outside clusters are read);
  * cells in the masked regions;
  * tracklets shorter than 60 frames.
* **Next:**
  * per-cell phase;
  * chemotaxis conditioned on phase: velocity relative to the wave direction before / during / after a cell fires;
  * wave direction estimated from the phase field itself, rather than the fixed direction used on Capture 4.
