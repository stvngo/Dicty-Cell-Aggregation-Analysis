# 23 · Relay, refractoriness and pacemakers: where do waves start, and do aggregates form there?

**Date** 2026-12-19 05:06 PST · **Host** rappel · **Code** `origins.py` (part A, field), `relay.py` (part B, cells).
* **Inputs:**
  * exp 19 phase field;
  * exp 21 V2 validity, ring phase and W = 7 directions (`qc_lib`);
  * exp 18 per-cell readout along exp 17 tracklets;
  * exp 16 clusters and labels.
* Earlier experiments are imported, never modified.

## Problems tackled
* **Relay.** Do cells fire shortly after their neighbours, with the delay growing with distance at the wave speed?
* **Refractoriness.** After firing, how long before a cell can fire again?
* **Pacemakers.** Do waves consistently start at certain places? Do aggregates later form there, or do aggregates
  become the sources? Are there individual "pacemaker" cells that fire ahead of their surroundings?

## Part A · Wave origins vs aggregates (`origins.py`, `runs/*-origins-<movie>/`)
### Method
* **Source score** = divergence of the propagation direction n, on V2 patches.
  * div n > 0: waves emanate (source); div n < 0: waves converge or collide.
* **Phase leaders** = V2 patches whose phase is ahead of all valid 8-neighbours.
* Both are averaged over 250-frame windows.
* **Late aggregates** = the fraction of frames in the last quarter of the movie in which a block is covered by exp 16
  clusters.
* **Test:** Spearman ρ across blocks between the source score and late-aggregate occupancy. Null: the aggregate map
  rotated or flipped (7 copies).

### Results (`origins_vs_aggregates.csv`, `source_maps.png`)

| movie | early coherent waves (frames 500–1750): ρ source vs late aggregates | later (frames 2000–2750): ρ | null range in those later windows |
|---|---|---|---|
| 5_1 | −0.06 to +0.06; mostly inside the null (one window, 1000–1250, at 0.06 vs null max 0.03) | **0.14, 0.20, 0.22** | max 0.07, 0.17, 0.19 |
| 5_2 | 500–1250: −0.03 to +0.03 (inside the null); **1250–1750: 0.10, 0.12** (null max 0.06, 0.08), as 5_2's streams form | 2000–2250: −0.02 | — |
| 31_2 | −0.07 to +0.03 (inside the null) | **0.12 (1750–2000), 0.26, 0.45** | max 0.11, 0.17, 0.14 |

* **Early waves do not start where aggregates later form**, at least within the field of view. The correlation appears once aggregation starts: 5_2 from frames ~1250–1750 (its clusters appear from ~frame 1400), 5_1 and 31_2 from ~2000.
  * The early waves are near-planar, with a wavelength (~2 mm) about the size of the view, so their sources are
    mostly outside it.
  * Visually, the early source maps are a fine speckle without large-scale structure.
* **Later, aggregates become wave sources.**
  * From frame ~1750–2000, compact source regions (red) appear on and around the aggregates: in 31_2, along the
    bottom-left aggregate outline and on the bottom-right aggregate.
  * The correlation with aggregate locations then rises above the null.
  * This matches exp 22: in 31_2, waves propagate outward from oscillating clusters.
  * The sequence is aggregates → sources, not early sources → aggregates.
* **The phase-leader map failed as a cross-check.**
  * Leaders are a near-constant 2–3% of valid patches, the maps are salt-and-pepper noise, and they do not correlate
    with the source score (ρ ≈ 0).
  * "Ahead of all 8 neighbours" mostly picks up noise at the single-patch scale. Not used.

## Part B · Relay, refractoriness, pacemaker cells (`relay.py`, `runs/*-relay-<movie>/`)
### Method
**Firings.**
* An upward zero crossing of each cell's own phase (its cAMP peak). Phase: exp 18 readout along tracklets of at
  least 200 frames, band-pass 4–12 min, Hilbert.
* A firing is kept if the cell's amplitude is above its noise level (time-permuted null; A95 = 0.15–0.19) **and** the
  field there passes V2 with a ring phase available.
* Valid firings: 10,868 (5_1, 1,250 cells), 4,136 (5_2, 471 cells), 12,948 (31_2, 1,462 cells).

**Relay.**
* Pairs of firings of different cells within 100 px and ±12 frames.
* Lag vs separation along the local propagation direction; a line fitted to the **mean** lag per 10 px bin,
  |s| ≤ 60 px.
* Control: each cell's firing train shifted by a random lag (±75 frames).

**Refractoriness.** Intervals between consecutive valid firings of the same cell, and the hazard function.

**Pacemaker cells.**
* Lead over surroundings at a firing = −(leave-one-out ring phase); > 0 means the cell fires first.
* Split-half reliability (odd vs even firings) for cells with at least 8 firings; null: permuted pairing.
* Lead vs the part A source score at the cell's position, and vs the mean lead of other cells within 40 px
  (individual vs regional).

### Results

| | 5_1 | 5_2 | 31_2 |
|---|---|---|---|
| relay speed, all pairs (µm/min) | **377** | **344** | **448** |
| relay speed by 500-frame window | 410 / 380 / 316 | 384 / 341 | 465 / 410 |
| field speed, same windows (exp 21 V2) | 346 / 333 / 240 | 335 / 290 | 359 / 298 |
| control slope (frames / px) | −0.003 | −0.001 | −0.0001 |
| inter-firing interval, median (5th pct) | 7.0 min (5.75) | 5.75 min (5.0) | 6.0 min (4.75) |
| pacemaker split-half ρ (permutation 95%) | **0.45** (0.09) | **0.27** (0.12) | **0.39** (0.08) |
| lead vs source score ρ | −0.07 | −0.06 | −0.12 |
| lead vs neighbours' lead ρ | −0.07 | −0.03 | −0.02 |
| spread of cells' mean lead (SD) | 20° (~22 s) | 17° | 23° |

1. **Cells relay the wave.**
   * Cells downstream along the wave fire later, linearly in distance and through zero (`relay.png`).
   * The control, with firing trains shifted, is flat.
   * The cell-level relay speed (344–448 µm/min) agrees with the field's wave speed to within ~15–35%.
     * It is systematically higher. Keeping only pairs within ±12 frames trims long lags and flattens the slope, and
       the field speed may still be ~10% low (exp 19: ratio to the cross-correlation speed 0.88–0.93).
   * Two independent measures agree: one cell firing after another, and the phase field.
   * *Superseded:* a first fit used the median lag per bin, an integer number of frames, so the slopes were quantised
     (several windows gave exactly 388.1 µm/min). Those runs are kept as `*_median_superseded`.
2. **Cells have a refractory period of about 5 minutes.**
   * Almost no cell fires again within ~4.5–5.75 min (5th percentile). The hazard is ~0 below ~4.75 min, then rises
     steeply. Intervals peak at 5.5–7 min, the cAMP period.
   * **The lower edge is not made by the filter.** With the band widened to 2–15 min (`band=8,60`), the median
     interval (5.5–6.75 min), the 5th percentile (4.5–5.75 min) and the first non-zero hazard (4.75–5.75 min) are
     unchanged. Relay speed and pacemaker reliability are robust too (split-half 0.30–0.44).
3. **Individual cells keep consistent timing offsets relative to their surroundings.**
   * Split-half ρ is 0.27–0.45, far above the permutation null.
   * It is **individual**, not regional: it is uncorrelated with neighbours' offsets and with the source score.
   * The offsets are small: ~±20° (±~20 s) around a median of −5°, i.e. cells on average fire ~5 s after their ring.
   * **Open:** whether this is intrinsic excitability (true leader / follower cells) or a cell-specific readout
     effect, e.g. a brighter neighbour consistently inside the readout disc, or cell shape.
   * These are not pacemakers in the sense of wave origins: no cell-level source was found inside the field of view.

## Summary for the mentor's questions
* **Relay: yes.** Cells fire in sequence at the wave speed (~350–450 µm/min, cell level), with a refractory period of
  ~5 min.
* **Pacemakers / origins:**
  * The early waves come from outside the field of view and do not mark the future aggregates.
  * Once aggregates form, **they become wave sources**: aggregates first, then sources.
* Individual cells keep small, consistent timing offsets (~±20 s) of unknown origin.

## Next
* **A wider field of view, or another movie with the source inside the view,** to see where waves start before
  aggregates exist. Capture 4 needs its raw wave channel (c0).
* **Leader / follower cells:** do early-firing cells move differently, and do they end up in aggregate cores?
* **Exp 24, the boundary question** (detection-count-free measures), then **exp 25, why the wave breaks up**, with a
  dedicated break-point method, since V2 excludes those patches.
