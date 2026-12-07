# 11 · Background-relative detection

**Date** 2026-12-07 00:18 PST · **Host** rappel · **Code** `relative_detect.py` (library), `calibrate.py`,
`synth_robustness.py`, `synth_texture.py`, `run_real.py`. Earlier experiments and `dictytrack/` are imported, never
modified.

## Problem tackled
This is open problem 1 of the 2026-12-06 review: **every cutoff was an absolute grey level**.
* Threshold 99 defines clusters.
* A smoothed intensity > 40 is the LoG floor for single cells (Trackers A and B, and the two-level tracker's cells).

The background is not constant, within or across movies:

| movie | background median over the movie | Tracker A spots within 15 grey levels of background, late frames |
|---|---|---|
| Capture 4 | ~50 → ~10 (cells aggregate) | 0% |
| 31_2 | 36–52, at the LoG floor | **57–66%** |
| 5_2 | rises to ~94 after frame ~2350 | **~75%** |

Consequences:
* In 5_2, LoG starts picking up background from frame ~2350–2400, and threshold 99 segments one giant false cluster
  after ~3100.
* In 31_2, background texture is tracked as cells throughout the movie.

The user's observation that started this experiment: "5_2's background starts to brighten at around 2300–2400 for LoG
... By 2500, it's already blowing up ... 31_2 seems to have the same problem ... many cells that persist throughout
the whole video".

Threshold 99 remains the reference for the TrackMate replica (exp 01–02). This experiment builds an alternative; it does
not change the replica.

## Method (`relative_detect.py`)
Each cutoff is measured from the frame's own **local background B(x, y)** and **noise level σ**:
* **B:** the 20th percentile in a ~64 px window, computed on a 4× block-averaged copy and smoothed back to full size.
  Cells and clusters don't pull it up. In 5_2's late frames, B varies from ~71 to ~112 across one frame; the
  brightening is uneven, so one value per frame would not do.
* **Residual r = image − B.** σ is the lower-tail spread of r (median − 15.87th percentile), which bright cells do not
  inflate.
* **Cells:** LoG peaks of r with response ≥ `k_snr` × (the lower-tail spread of the LoG response), and smoothed residual
  ≥ `k_contrast` × σ. Columns `SNR` and `CONTRAST` are stored per spot.
* **Clusters:** regions with r > `cluster_delta`, at least 300 px. `run_two_level()` reuses exp 10's linking and event
  code unchanged.

## Results
### Calibration (`runs/*-calibrate/`)
* The background and noise estimates behave as expected on all four movies (`frame_stats.csv`):
  * Capture 4: B falls from 33 to 9 and σ from ~25 to ~1 as the carpet clears.
  * 31_2: B stays at 28–46.
  * 5_2: B rises from 23 to 87 late in the movie (spatial range 71–112).
* **`cluster_delta` = 85 grey levels above local background** reproduces Capture 4's threshold-99 cluster masks best:
  IoU 0.85, against 0.70–0.84 for 70–100 (`cluster_delta_calibration.csv`).

### Cell cutoffs on synthetic ground truth (`runs/*-synth/`, exp 03 benchmarks)
* **First grid too strict.** `k_snr` 3–6 with `k_contrast` 1.5–3 gave recall 0.30 vs 0.70 for the absolute floor. In
  dense phases the lower-tail σ includes cell texture (σ ≈ 20–25), so "background + 0.5 σ" is already about the old
  floor of 40. Log: `logs/synth_grid1_too_strict.log`.
* **Second grid.** Best on mean IDF1: `k_snr = 0.5, k_contrast = 0`.

  | benchmark | detector | recall | precision | switches / 100 links | IDF1 |
  |---|---|---|---|---|---|
  | early | absolute LoG | 0.704 | 0.983 | 0.33 | 0.581 |
  | early | relative (0.5, 0) | 0.716 | 0.978 | 0.33 | 0.587 |
  | full | absolute LoG | 0.469 | 0.970 | 1.53 | 0.286 |
  | full | relative (0.5, 0) | 0.482 | 0.954 | 1.54 | 0.295 |

  Stricter settings trade recall for precision and fewer switches (e.g. `k_snr` 2: recall 0.48, switches 0.15).
* **The offset / drift robustness test did NOT reproduce the real failure.** Adding +30 grey levels, or a 5_2-like
  drift rising to +60, barely changed the absolute detector (e.g. early-benchmark recall 0.731 with +30). LoG responds
  to curvature, not to constant offsets, and the simulator's background is smooth. **The real failure mode is
  background texture**, not brightness. Hence step 3.

### Texture robustness (`runs/*-synth_texture/`, `runs/*-synth_combined/`)
**What was added.** Gaussian noise → 5×5 max → centred 51-frame box, scaled to σ = 6 grey levels (about real 31_2), plus
+30 grey levels. This reproduces the real failure.

**Full benchmark, with texture.**

| detector | spots / frame | recall | precision | switches / 100 links | IDF1 |
|---|---|---|---|---|---|
| absolute LoG (Tracker A) | 1752 | 0.505 | **0.496** | 2.46 | 0.213 |
| relative (1.0, 0.5) | 1305 | 0.481 | 0.621 | 2.38 | 0.227 |
| relative (1.0, 1.0) | 1042 | 0.474 | 0.760 | 2.40 | **0.238** |
| relative (1.5, 1.0) | 869 | 0.446 | **0.843** | 2.29 | 0.237 |
| relative (1.5, 1.0) AND floor 40 | 869 | 0.446 | **0.843** | 2.29 | 0.237 |

**The cost is in the dense single-cell carpet** (`early` benchmark):

| detector | recall, clean | IDF1, clean | recall, textured | IDF1, textured |
|---|---|---|---|---|
| absolute LoG | 0.704 | 0.581 | 0.741 | 0.549 |
| relative (1.5, 1.0) | 0.557 | 0.533 | — | 0.512 |

**Intermediate setting.** (1.0, 0.5) AND floor 40 loses less on the dense benchmark (recall 0.647, IDF1 0.569 clean) but
gains less on the textured one (precision 0.634).

### Real movies (`runs/*-real-<movie>-<setting>/`, scored with exp 12's DIC / c1 brightfield check)
Share of tracked spots sitting on a dark brightfield object; replica bright cells ≈ the score's ceiling for real cells.
Random background = 5%.

| movie, frames | replica | absolute LoG (Tracker A) | relative (1.5, 1.0) | **relative (1.5, 1.0) AND floor 40** |
|---|---|---|---|---|
| Capture 4, all | 45% (140 spots/fr) | 63% (837) | 57% (960) | **65% (656)** |
| Capture 4, 0–1250 | 46% | 50% (1751) | 48% (1222) | 48% (1218) |
| Capture 4, 1250–4000 | 40% | 89% (421) | 63% (840) | **88% (401)** |
| 5_1, all | 42% | 54% (1066) | 47% (1055) | **54% (834)** |
| 5_1, 2000–4000 | 59% | 81% (474) | 52% (842) | **89% (402)** |
| 5_2, all | 42% | 34% (1826) | 42% (1117) | **42% (1098)** |
| 5_2, 2400–3100 | 55% (92) | 23% (1749) | 36% (874) | **36% (839)** |
| 5_2, 3100–4000 | 30% | 20% (2681) | 19% (1157) | 19% (1157) — unsolved |
| 31_2, all | 56% | 50% (1361) | 56% (958) | **57% (940)** |
| 31_2, 1750–2964 | 63% | 42% (1369) | 65% (834) | **66% (802)** |

(The relative (1.0, 0.5) setting was too permissive on real data, e.g. 5_1 38% vs 54%; see
`runs/*-real-*-snr1_c0.5/`.)

**Two complementary failure modes.**
* **Relative cutoffs alone over-detect on dark, clean backgrounds.** Late Capture 4 and 5_1 have σ ≈ 1 grey level,
  so 1.5× noise admits faint texture: 840 spots at 63% vs the absolute floor's 421 at 89%.
* **The absolute floor alone over-detects on raised backgrounds** (31_2, 5_2).
* **Requiring both** matches the better of the two in every window. On 31_2 and 5_2 it reaches the replica's support
  with 31–40% fewer spots than Tracker A; elsewhere it equals Tracker A.

**Remaining costs and failures.**
* **Dense carpet.** In Capture 4 frames 0–1250, the spots the combined rule drops (about 530 per frame) are about as
  DIC-supported (~54%) as the ones it keeps. It loses real dim cells there; on synthetic data, dense-phase recall
  falls from 0.70 to 0.56.
* **5_2 after frame ~3100 is unsolved** by every rule (~19–20% support): the brightened background carries strong
  texture. It needs a different approach (see next steps).

Two-level-relative runs (clusters = residual > 85 grey levels, ≥ 300 px, plus combined-rule cells) are in
`runs/*-real-*/two_level_rel/`, e.g. Capture 4: 517 cluster lineages (188 persistent), 1.90 M cells, 3,729 JOIN / 3,056
LEAVE.

## Recommendation
* **Default for new movies and for late or aggregated phases:** relative LoG (`k_snr` 1.5, `k_contrast` 1.0) **and**
  absolute floor 40 (`RelParams(k_snr=1.5, k_contrast=1.0, abs_floor=40)`). It is robust to raised and drifting
  backgrounds and as good as Tracker A on clean ones.
* **For the dense single-cell carpet of Capture 4 and 5_1,** where per-cell statistics matter most, Tracker A
  (absolute floor) keeps about 30% more cells of equal DIC support. Choose by question, or use the next step.
* Clusters: residual > 85 grey levels above local background (IoU 0.85 with threshold 99 on Capture 4).

## Next steps
1. **Crowding-adaptive cutoffs.** Relax `k_snr` / `k_contrast` where the local density of detections is high (the
   dense carpet), keeping the strict rule where cells are sparse.
2. **Late 5_2:** use temporal statistics of each pixel (texture is static or slow; cells move) or the DIC channel
   directly as a detector.
3. Register the combined-rule tracks in `analysis/capture4-tracker-comparison-*/registry.py` for the physics read-outs.
