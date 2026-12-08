# 16 · Two-level tracking on the brightfield (DIC) channel: 5_1, 5_2, 31_2

**Date** 2026-12-08 02:13 PST · **Host** rappel · **Code** `dic_track.py` (library), `run_real.py` + `run_all.sh`,
`tracklets.py`, `masks.py`, `render_dic.py` + `render_all.sh`, `build_label_kit.py` + `label_kit_template.html`,
`score_labels.py`; diagnostics `diagnose.py`, `dimming_test.py`, `grain.py`, `persist_test.py`, `rel_contrast.py`,
`floor_sweep.py`; visual tuning `look_masks.py`, `look_grid.py`, `look_zoom.py`, `look_clusters.py`, `look_noise.py`,
`look_full.py`. Earlier experiments are imported, never modified. Capture 4 is not used: its cells are too dense, and
its c1 channel is not a true DIC image (exp 14).

## Problems tackled
* **The time-convolved fluorescence cannot give instantaneous kinematics.** Fluorescence also fails on late 5_2
  (exp 11–15). Exp 14 showed that the DIC channel sees the cells and that its speeds are 2–4× the fluorescence speeds.
  It had no masks, no clusters and no review.
* **The user's observations on the DIC movies (2026-12-08):**
  1. **Dish edge.** The round edge of the petri dish (top right) is dark throughout the movie.
  2. **Dimming.** The DIC brightness falls from the start until frame ~1000–1300 and then plateaus (5_1, 5_2), or
     keeps falling all movie (31_2). Diagnose it and measure whether it affects detection and tracking.
  3. **Foreign organism.** In 31_2 a separate organism grows on the right and top right. Mostly ignore it.
* **Found here: exp 14's detector misses most dim cells in the dense carpet** (about 1 in 4 found in early 5_2). Its
  noise unit is measured from the image itself, and crowded cells inflate it, the same failure as exp 15's on
  fluorescence.

## 1 · Brightness over time (`runs/*-diagnose-*`, `runs/*-dimming_test-*`)

| movie | background, last / first frames | shape | relative frame-to-frame noise, early → late |
|---|---|---|---|
| 5_1 | 0.68 | falls until ~1300, then flat | 1.26% → 1.13% |
| 5_2 | 0.71 | falls until ~1300, then flat | 1.46% → 1.14% |
| 31_2 | 0.56 | falls through the whole movie (a +8% step at frame ~370) | 2.03% → 1.95% |

* **The dimming is uniform.** All 16 tiles (128 px) of the field fall by the same factor within ±0.07, apart from a
  few small sudden steps (`brightness_vs_time.png`).
* **The noise dims with the signal.** Frame-to-frame noise relative to the background does not grow; it shrinks
  slightly. So the dimming is a pure change of gain.
* **No effect on detection.** The detector works in units of local background and noise, so it is
  scale-invariant. Scaling early frames to the late brightness, with noise matched to the late noise (none needed
  to be added), reproduced 100% of the detections, with zero position shift and an identical SNR.
* Detection counts do change over the movie (2,500 → 700 per frame in 5_1), but they follow aggregation, not
  brightness. The count is flat over frames 0–1100 while the brightness falls 30%.

## 2 · Exclusion masks (`masks.py` → `masks/<movie>.npz`, `masks/masks.json`; `runs/*-masks/masks_*.png`)

**Dish edge (all movies).**
* The whole-movie mean image (each frame divided by its median) is smoothed by 4 px. Pixels below 0.55, in regions
  touching the border, are masked and dilated by 6 px.
* Masked area: 1.3% of the field (5_1), 1.0% (5_2), 4.1% (31_2).
* Exp 14 found fewer spots per area inside it than outside: the rim is too dark to see cells. Masking keeps tracks
  out of it.

**Foreign organism (31_2).**
* Straight, rod-like crystalline structures grow leftward from the right edge (one reaches x ≈ 270 by the end),
  plus a crystalline mass in the top-right corner.
* Placed by hand from 16 px-grid zooms of frames 59 / 1037 / 1925 / 2933 (`look_zoom.py`): two bands of half-width
  9 px and one polygon, 5.5% of the field.
* Exp 14's detection density there was 9.4 per 1000 px² per frame, against 7.5 elsewhere.
* The mask is static: the final extent is masked for the whole movie, so early cells crossing the band are lost
  there.
* The dark branching streams of late 31_2 are cells and are not masked.

## 3 · Detecting dim cells in the crowded carpet (`look_noise.py`, `grain.py`, `persist_test.py`, `rel_contrast.py`, `floor_sweep.py`)
Crops of 128 px from dense, streaming and sparse frames were compared visually for each variant (`runs/*-look_noise`,
`runs/*-look_full`).

| noise unit for the LoG / darkness cutoffs | dense carpet | sparse late frames | verdict |
|---|---|---|---|
| spatial, from the frame itself (exp 14) | misses most grey cells (5_2, frame 400: 80 in the crop) | clean | crowding inflates the unit |
| **temporal**: frame t+1 − frame t−1 | finds almost all (313) | **hundreds of spots on near-uniform background** | blind to background structure |
| spatial noise of background pixels, iterated (`hybrid`) | collapses (51): the carpet *is* the field | cleaner | superseded |
| temporal + track persistence ≥ 10 frames | — | removes only 1–4% | background spots persist |
| temporal minus a fixed-pattern grain map | — | the grain is mostly not static (lag-2 correlation 0.1–0.25) | not used |
| temporal noise as a local map (64 px blocks) | — | no change: the dim periphery is the issue, not noise | kept (harmless) |
| **combined (chosen)** | **5_2: 1085 → ~2900 detections per frame** | **+100–130 per frame (13–20%)** | **used** |

**Combined rule.** Keep every exp 14 (spatial-unit) detection. Add temporal-unit detections more than 2 px from
them whose contrast against the field's bright level is at least 8%: (local background − cell) / 90th percentile of
the background map.

**Why the floor is set against the field's bright level.**
* The added spots on sparse late frames sit mostly in the dim, vignetted periphery.
* Against the *local* background they look relatively strong; against the field's bright level they do not.

**Calibration of the floor** (`runs/*-rel_contrast`, `runs/*-floor_sweep`).
* Relative contrast of the extra (temporal-only) spots, median:
  * dense frames: 0.085–0.15 (visibly cells);
  * sparse frames: 0.035–0.05.
* Spots added per frame at floor 0.08:
  * dense: 582 (5_1), 1,842 (5_2), 912 (31_2);
  * sparse: 132, 100, 129.
* A floor of 0.06 adds 217–456 per sparse frame.
* **Open:** whether the remaining sparse additions are faint real objects. The labels (section 6) decide this.

## 4 · Tracking (`dic_track.run`, `run_real.py`; `runs/*-<movie>_dic/`)
**Clusters.** Connected regions of the smoothed darkness map above 6 noise units, at least 150 px, outside the masks.
* One TrackMate-identical contour each (exp 10's code), linked by mask overlap.
* The threshold was chosen visually (`runs/*-look_clusters`) from cl_k 4 / 6 / 9:
  * 4 turns whole cell streams into clusters;
  * 9 misses compact aggregates;
  * 6 catches compact aggregates and the darkest stream segments and leaves single cells alone.
* There are no clusters in the early carpet.

**Cells.** The combined detector, outside masks and clusters. Linked with the AKT port + gap closing (≤ 5 px), with
JOIN / LEAVE events (exp 10).

| movie | cell spots (added by temporal rule) | cluster lineages (persistent ≥ 20 fr) | JOIN / LEAVE | tracklets ≥ 100 frames (spot share) | stationary tracklets (spot share) |
|---|---|---|---|---|---|
| 5_1 | 6.82 M (16%) | 866 (141) | 4,077 / 2,828 | 23,142 (72%) | 1,377 (8.0%) |
| 5_2 | 6.37 M (37%) | 738 (117) | 3,405 / 2,491 | 24,908 (62%) | 724 (4.0%) |
| 31_2 | 6.11 M (17%) | 1,161 (234) | 5,441 / 3,808 | 16,454 (76%) | 2,358 (17.8%) |

**Speeds** (5-frame displacement on tracklets, µm/min; median, with the 90th percentile in brackets) are close to
exp 14's:

| movie | frames | exp 16 | exp 14 |
|---|---|---|---|
| 5_1 | 0–1333 | 1.49 (4.4) | 1.45 (4.1) |
| 5_2 | 0–1333 | 2.15 (6.0) | 1.98 (5.2) |
| 31_2 | 1976–2964 | 1.94 (9.6) | 1.35 (8.2) |

**Visual check** (`tails_f*.png`: 40-frame tracklet tails, cluster outlines, masks):
* **Dense 5_2.** Nearly every grey cell carries a short tracklet.
* **5_1 streams.** Tracklets follow the cells, and two dark stream segments are clusters.
* **31_2, frame 1482.** Compact aggregates are clusters, and the rod is inside its mask.
* **Late 5_2.** Clean; very few background spots.
* **Remaining errors.** A few tracklets jump 30–50 px (linking errors). Two markers sometimes sit on one larger cell
  (seen in the label kit).
* **31_2 has the most stationary tracklets (18% of spots).** Probably debris and immobile cells. They are flagged in
  `tracklets.parquet` (exp 12's criterion), not deleted.

**Superseded inside these runs.**
* `run_real.py` first defined a "track" as a connected component of the whole link graph. Merge/split links (17–26 k
  per movie) chain many cells into giant components, so the first tail images drew lines across the field and the
  per-track statistics were meaningless.
* Tracklets are now one-in/one-out chains (`tracklets.py`, as exp 14), recomputed from the saved outputs.
* The old table is kept as `tracks_components_superseded.parquet`. The `tracks` / `stationary_tracks` entries of each
  run's `summary.json` refer to it; `tracklets_summary.json` replaces them.

## 5 · Review videos (`videos/<movie>_twolevel_fade900.mp4`, `render_dic.py`)
* The DIC frame is shown with its own contrast window (display only, to undo the dimming).
* Cell tracklets have fading trails (900 frames), and cluster contours carry IDs.
* JOIN (white ring) and LEAVE (yellow ring) events are shown, with the masks outlined in yellow.
* `--invert` shows cells bright on dark.

## 6 · Labels: how to validate without ground truth (`build_label_kit.py`, `score_labels.py`)
`runs/*-label_kit/label_kit.html` is a self-contained offline page, copied to the Mac as
`data/labeling/dic_label_kit_exp16.html`.
* **Crops.** 24 crops: 3 movies × 4 phases (dense carpet, early streams, streams/aggregation, sparse) × 2 random
  positions away from the masks. The crop size grows from 64 px (dense) to 128 px (sparse); 1,095 markers in total.
* **Blind.** Markers do not reveal which rule found them.
* **Interaction.**
  * Click a marker to cycle it: correct → wrong → unsure.
  * Click empty space to add a missed cell.
  * A / S / D flip to frames −10 / 0 / +10 to see motion.
* **Export.** The labels download as JSON.

`score_labels.py LABELS.json runs/*-label_kit/crops.json` gives precision and recall by movie × phase, and precision
by rule (spatial vs temporal unit). This calibrates the 0.08 floor.

## 7 · User review of the videos and follow-up checks (2026-12-08; `check_saturation_links.py`, `runs/*-check_saturation_links`)
**User's observations, from watching the three videos.**
* Linking is slightly jumpy in every movie, worst at the beginning: long straight track segments cross the screen
  where a cell should move a few pixels at most. This drops substantially later in the movie.
* In the second half, tracks are of very high quality. In late 5_2 the dispersing cells' tracks "genuinely look
  like particle movements".
* **Not all cells are detected at first:** 5_1 until frame ~150–300, 5_2 until ~500–600. The user suspects the high
  early brightness.
* 31_2 detects most cells from the start and links far better. Its brightness barely drops at first.
* The "stationary" tracklets are cells that stay still for a while: the same cell's detection persists in place.
  They are not debris.

**Check 1: early under-detection.** Detection density in the central 200 px, first 50 frames vs frames 400–600:

| movie | centre (per 1000 px²) | periphery |
|---|---|---|
| 5_1 | 9.2 → 12.6 (**−27%** early) | 10.2 → 11.9 (−14%) |
| 5_2 | 8.3 → 11.4 (**−27%**) | 9.3 → 11.4 (−19%) |
| 31_2 | 14.3 → 14.6 (flat) | 13.7 → 14.1 (flat) |

The observation is confirmed, strongest in the bright centre and absent in 31_2. My own stills agree (5_1 frame 40,
5_2 frame 100): grey cells in the bright centre have no marker, while those in the periphery do.

**It is not camera saturation.**
* 5_1 / 5_2 start with a centre median of ~54,000 counts and a maximum of ~60,000, below the 65,535 ceiling.
* Under 0.5% of centre pixels are within 2% of the movie's maximum.
* 31_2 starts at ~28,000.

**Open.** The early bright frames have lower cell contrast. This could be a non-linear camera response near high
counts, or a real change (cells settling onto the substrate). It is not the global dimming itself, which exp 16
showed is harmless as a pure gain change. A test: follow the same tracked cells from frame ~50 to ~500 and see
whether their relative contrast rises.

**Check 2: the long straight links come from the Kalman stage, not from gap closing.**
* Links longer than 10 px are 0.03–0.4% of links: 7.9 k (5_1), 14.7 k (5_2), 6.2 k (31_2); of those, 1.2 k / 2.3 k /
  1.0 k are over 30 px.
* They are most frequent in frames 0–300.
* They bridge 8–17-frame gaps. Gap closing is capped at 5 px, so it cannot make them.
* The cause is AKT's occlusion handling: a Kalman filter that loses its cell keeps predicting along its estimated
  velocity for up to `max_frame_gap` = 30 frames. A detection within the 5 px search radius of that drifted
  prediction is then linked.
* Early, detections are missed (check 1) and velocity estimates are noisy, so the prediction runs off in straight
  lines.
* **Fix for the next iteration:**
  * limit Kalman coasting to a few frames;
  * cap a link's displacement by the frame gap (e.g. ≤ 5 px + 1 px per missed frame);
  * then apply exp 12's track filter (duration ≥ 10) for analyses.

## Conclusions so far
* **The dimming is harmless.** It is a uniform gain change, and the detector is scale-invariant.
* **The dish edge and the 31_2 organism are masked** (1–4% and 5.5% of the field).
* **The crowding-proof combined detector roughly triples the dense-carpet detections in 5_2** and adds +16–17% in
  5_1 / 31_2. It stays clean on the bright part of sparse frames.
* **The two-level DIC tracks are the first instantaneous (15 s) cell trajectories for the new movies.**
* **The stationary tracklets are cells resting in place** (user review); keep them.
* **Pending:**
  * the labels, to measure precision and recall and settle the floor;
  * the linking fix (Kalman coasting + displacement cap);
  * the cause of early under-detection in 5_1 / 5_2.
