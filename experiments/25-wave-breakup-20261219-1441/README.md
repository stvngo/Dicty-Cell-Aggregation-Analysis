# 25 · Why does the cAMP wave break up?

**Date** 2026-12-19 14:41 PST · **Host** rappel · **Code** `breakup.py` (`method=plaquette` | `method=loop`).
* **Inputs:**
  * exp 19 phase field and occupancy;
  * exp 21 noise level A95, V2 validity, W = 7 directions and null construction.
* Earlier experiments are imported, never modified.

## Problem tackled
**Wave coherence** (mentor). Exp 19–21 showed that the coherent wave covers most of the field until frame
~1500–2500, and that the measurable wave area then shrinks. Two pictures fit that:
* **(a) Spiral break-up.** The wave fragments into many phase singularities: spiral cores and broken fronts.
* **(b) Loss of the medium.** Relay needs cells, so the wave cannot cross the gaps that aggregation opens, and it
  survives only as islands.

**Exp 19 counted singularities** on its loose validity, which exp 21 showed is mostly noise late in the movies.
Exp 21's V2 cannot count them: requiring neighbours to agree excludes the patches next to a break point by
construction. So a dedicated method is needed.

## Method
1. **Amplitude-valid patches.** Occupied, no long gap, and amplitude ≥ A95 (exp 21 noise level), without requiring
   neighbours to agree.
2. **Smoothing.** Normalised convolution of the complex field over (2 frames, 1.5 × 1.5 patches).
3. **Singularities**, by two methods:
   * `plaquette`: 2 × 2 plaquettes with winding ±2π, all four corners valid.
   * `loop`: winding around the perimeter of a 5 × 5 square, where only the 16 perimeter patches must be valid.
     Detections from the same core are merged.
   * **Why two:** a true singularity is an amplitude zero, so requiring the corners to be above noise could exclude
     real cores. The loop method allows a low-amplitude core.
4. **Tracking.** Frame to frame, same charge, ≤ 1.5 patches. **Persistent** = lifetime ≥ 10 frames (2.5 min).
5. **Null.** The same pipeline on the field with every patch's series circularly shifted (exp 21 null 2).
6. **Tests:**
   * local occupancy percentile at persistent break points vs all valid positions of the same frame;
   * distance to the nearest gap (smoothed occupied fraction < 0.08);
   * wave speed (exp 21, W = 7) vs local occupancy within 500-frame windows;
   * timeline of break points vs gap fraction.

## Results (`runs/<ts>-<movie>[-loop]/`: `summary.json`, `breakup.png`, `breakpoint_maps.png`)

| movie | method | singularities (tracks): real | null | persistent tracks: real / null | occupancy percentile at persistent break points (median; p vs 0.5) |
|---|---|---|---|---|---|
| 5_1 | plaquette | 186 (53) | 128,085 (19,758) | 5 / 4,142 | **0.09** (p = 5e-8, n = 70) |
| 5_1 | loop | 66 (15) | 61,675 (10,969) | 2 / 1,855 | **0.26** (p = 0.003, n = 30) |
| 5_2 | plaquette | 223 (98) | 33,737 (6,400) | 2 / 998 | **0.27** (p = 1e-4, n = 29) |
| 5_2 | loop | 94 (21) | 6,105 (1,239) | 3 / 181 | **0.15** (p = 4e-5, n = 22) |
| 31_2 | plaquette | 168 (43) | 50,689 (8,326) | 4 / 1,653 | **0.18** (p = 5e-11, n = 59) |
| 31_2 | loop | 87 (19) | 19,020 (3,568) | 2 / 574 | **0.10** (p = 4e-9, n = 29) |

1. **The real wave field has almost no break points**, under both methods. There are 66–223 singularities in a whole
   movie, with 2–5 persistent ones. The null (independent patches) gives 6,000–128,000. Wherever the oscillation is
   above noise, the phase field is smooth: no spiral turbulence.
   * The loop method gives the same answer, so this is not caused by excluding low-amplitude cores.
   * Persistent break points appear only late: 5_1 frames ~2000–3500, 5_2 ~2000–2500, 31_2 ~1500–2500. That is when
     the gap fraction rises from under 1% to 30–70%.
2. **The few break points sit in low-density places.** The local occupancy at persistent break points ranks at the
   9th–27th percentile of the valid positions in their frame. Distance to the nearest gap is mixed (closer than
   random in 31_2 and 5_1-loop, farther in 5_2): the samples are small.
3. **Visually, the wave shrinks into islands** (`breakpoint_maps.png`, 5_2 frames 2469–2471, loop method).
   * Most of the field is gap, with no cells. Phase survives only in small islands around the aggregates and
     streams.
   * The single persistent break point sits on the edge of such an island, next to the top-right aggregate.
4. **Wave speed vs local density is inconsistent.**
   * Positive during the coherent period in 31_2 (500–1000: ρ = 1.0; 1000–1500: 1.0; ~280 → 330 and 325 → 380
     µm/min across density quintiles) and in 5_2 (0.9, 1.0).
   * Mixed or negative later and in 5_1.
   * Each window has only 5 quintile points. This suggests, but does not establish, that waves run faster where
     cells are denser while the wave is coherent.
5. **Timeline.** Break-point density and gap fraction rise together late (lagged ρ 0.1–0.5 at all lags). This is a
   shared trend: neither leads.

## Answer to the coherence question
* **Picture (b): the wave loses its medium; it does not shatter into spirals.**
  * As aggregation opens gaps without cells, the area that can carry the cAMP wave shrinks into islands around
    streams and aggregates. Between islands there is no relay, hence no wave.
  * Inside the islands the phase stays smooth.
  * The rare break points sit at low density, at the edges of the islands.
* This ties together:
  * exp 21: the coherent area shrinks;
  * exp 22–23: aggregates become oscillating wave sources;
  * exp 24: the wave does not open lasting gaps; the gaps come from aggregation.

## Limits
* **Smoothing** over 1.5 patches (~45 µm) and 2 frames annihilates ± singularity pairs closer than ~3 patches
  (~90 µm). Micro-spirals that small would be missed. Spirals at the wavelength scale (~2 mm) would not.
* **The field of view (~1.9 mm) is about one wavelength.** Large spirals with cores outside the view cannot be
  counted.
* **Persistent break points are few** (2–5 per movie), so their location statistics rest on 22–70 break-point
  frames.

## Next
* **Write-up:** update the mentor and PI documentation with exps 16–25, and CLAUDE.md.
* **Validation still pending:** the user's DIC labels (exp 16 kit), and the Capture 4 cross-check with the RF-DETR
  masks (needs Capture 4's raw wave channel, c0).
