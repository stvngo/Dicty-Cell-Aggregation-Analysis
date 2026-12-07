# Capture 4: tracker comparison on the physics read-outs

**Date** 2026-12-07 00:20 PST · **Host** rappel · **Code** `registry.py` (tracker registry and loaders), `compute.py` (all
derived tables), `plots.py` (all figures and `data/key_numbers.json`). Shared code in `experiments/dictytrack/` and every
earlier experiment folder is only imported or read, never modified.

## Goal
Every tracker built so far runs on the same movie ("Capture 4 – Position 1", `highdensity_timeconvol`, 4000 frames). This
analysis checks whether the **physics conclusions** of `analysis/edge-features-3.ipynb` depend on the tracker:
* wave-alignment cosine vs time, including the "early −1 peak" question;
* MSD;
* nearest-neighbour distances;
* a few cheap extras: object counts, speeds and stationary edges.

There is **no ground truth** on the real movie, so agreement between trackers is the evidence.

## Trackers (registry in `registry.py`)
All tables are converted to **forward movie time** (frame 0…3999). Edges point from the earlier spot to the later one;
`registry._clean` checks this with an assertion. `P = /home/stvngo/research/dicty/experiments` (main clone; the run
outputs are DVC-tracked and are not in the worktree).

| key | label | level | source | conversion |
|---|---|---|---|---|
| `trackmate` | TrackMate trial_5 (reference) | cluster | `dictytrack.io.load_reference("trial_5", time="forward", n_frames=4000)` (parquet cache of `results/trial_5`) | the loader un-reverses time and swaps source/target |
| `replica` | native TrackMate replica (exp 02) | cluster | `P/02-akt-replica-20261205-1540/runs/20261205-154632-sw_m3/{spots,edges}.parquet` | FRAME → 3999 − FRAME, swap source/target; keep spots that appear in an edge (561,031 of 561,866) |
| `A` | A: LoG + Kalman/gap closing | cell | `P/08-best-on-real-20261205-1910/runs/20261205-190226-timeconvol_log_r3_q3+aktgap/` | forward already |
| `B` | B: hybrid (threshold-99 regions ≥ 1000 px² as one object + LoG elsewhere) | mixed | `P/08-best-on-real-20261205-1910/runs/20261205-190226-timeconvol_hybrid99_log_big1000+aktgap/` | forward already |
| `2L300_cells` | two-level tracker, cells outside clusters ≥ 300 px² | cell | `P/10-two-level-tracker-20261206-0414/runs/20261206-042215-timeconvol_A300/{cells,cell_edges}.parquet` | forward already |
| `2L300_clusters` | two-level tracker, clusters ≥ 300 px² | cluster | same run, `{clusters,cluster_edges}.parquet`; spot ID = `NODE`, AREA = `N_PIXELS` | forward already |
| `2L1000_clusters` | two-level tracker, clusters ≥ 1000 px² | cluster | `P/10-two-level-tracker-20261206-0414/runs/20261206-043240-timeconvol_A1000/{clusters,cluster_edges}.parquet` | forward already |
| `2L1000_cells` | two-level tracker, cells outside clusters ≥ 1000 px² | cell | same A1000 run, `cells`/`cell_edges` | computed; drawn only in Fig. 09 (otherwise ≈ B) |

**What "level" means:**
* `cluster`: one object per thresholded region or aggregate. TrackMate's spots are threshold-99 regions of any size ≥ 19 px², so they mix bright single cells and aggregates. The notebook treats each one as a "cluster".
* `cell`: one LoG spot ≈ one cell.
* `mixed`: B, which has both kinds of objects in one graph.

The two levels of the two-level tracker are analysed as **separate trackers**. JOIN/LEAVE events are not used as links.

**Adding a tracker** (e.g. the exp 11/12 detectors):
1. Write a loader that returns forward-time `spots` (ID, FRAME, POSITION_X, POSITION_Y, AREA) and `edges` (SPOT_SOURCE_ID → SPOT_TARGET_ID).
2. Add a `TrackerSpec(name, label, loader, colour, level)` to `REGISTRY`.
3. Run `compute.py <name>`, then `plots.py`.

A tracker with `default=True` enters every figure. Colours are fixed per tracker (dataviz reference palette). The replica
uses TrackMate's hue with a dashed line.

## Conventions (follow edge-features-3, verified against cells 1, 8, 13, 15, 17, 109, 124)
**Units.**
* 3.731309 µm/px; 15 s/frame. Time axes are in movie frames (1 frame = 15 s; 4000 frames = 1000 min).
* MSD lags are in minutes. Speeds are in **µm/min** (= 60 × the notebook's µm/s).

**Coordinates.**
* Tables use image coordinates (x right, y down).
* Every displacement is flipped to math coordinates (**V_y negated**).
* Check: in frames 1000–1400 the mean velocity has vx > 0 and vy > 0 (toward the top right) while the mean cosine is < 0.

**Wave direction and cosine.**
* The wave is the fixed unit vector **(−0.875, −0.485)** in math coordinates, pointing down-left.
* cos = v̂·ŵ. **cos ≈ −1 means moving against the wave, toward the top-right cAMP source (chemotaxis).**
* **Zero-length displacements have no direction and are excluded** from every cosine and angle statistic. They are counted in Fig. 12.

**Velocities.** Two kinds are computed:
* **Per edge**: displacement between linked spots ÷ the edge's Δt in frames. About 1% of edges span more than 1 frame (Kalman coasting).
* **Δt = 5 frames**: displacement between a spot and the spot of the **same linear tracklet** exactly 5 frames later.

Each sample is placed at the time midpoint of its two spots and binned into **50-frame bins** (12.5 min).

**Linear tracklets.** A linear tracklet is a maximal chain whose interior nodes have in = out = 1, so merges and splits end it. This is the same definition as exp 08's `cosines()`. Tracklets are the "tracks" for Δt = 5 velocities and for MSD. TrackMate's TRACK_IDs can contain merge/split trees, and the other trackers don't all have IDs.

## Methods per figure (`figures/`)
| # | figure | method |
|---|---|---|
| 01 | `01_mean_cosine_vs_time.png` | Mean cos per 50-frame bin. Panels: per edge; Δt = 5; samples per bin. Bins with < 30 samples are not drawn. Bands are ±2 SEM, shown for cluster-level trackers only; SEM treats samples as independent, so it is optimistic. |
| 02 | `02_extreme_cosine_fractions.png` | P(cos < −0.95) and P(cos > +0.95) per bin for each tracker (solid: Δt = 5, dotted: per edge), against the isotropic value arccos(0.95)/π = 0.101. The inset table gives frames 0–300. |
| 03 | `03_cos_time_hist2d_colnorm.png` | 2D histogram of time (50-frame bins) × cos (0.05 bins), **column-normalised**: each time column is a probability density over cos. **Log colour scale.** Per edge and Δt = 5. Columns with < 30 samples are hatched. |
| 04 | `04_cos_time_ratio_to_isotropic.png` | Heatmap of log₂(observed fraction ÷ isotropic fraction) per (time, cos) bin, Δt = 5. The isotropic fraction of a bin [a, b] is (arccos a − arccos b)/π. This removes the arcsine edges, so any departure from isotropy is visible directly. |
| 05 | `05_cos_time_3d_ratio_surface.png` | 3D surface of the same observed/isotropic ratio (100-frame × 0.1 bins), for 6 trackers. It is drawn with our own matplotlib meshgrid (`indexing="ij"`, Z[i, j] = (time i, cos j), shape asserted), **not** `analysis/utils.plot_3d_distribution`. The raw density as 3D bars was unreadable: the arcsine edge bars hide the rest. |
| 06 | `06_msd_track_relative.png` | **Track-relative MSD** as in the notebook (cells 109/113): ⟨\|r(t) − r(tracklet start)\|²⟩ over tracklets alive at lag t. Only lags with ≥ 50 tracklets are drawn; the right panel shows how many tracklets survive. α is a log–log least-squares slope over **2–10 frames** (0.5–2.5 min, inside the 51-frame smoothing window) and over **50–250 frames** (12.5–62.5 min, above it). |
| 07 | `07_msd_time_windows.png` | **Time-averaged lag MSD**: all pairs on the same tracklet at exact lag τ, for 48 log-spaced lags (1–2000 frames), with **both ends inside the window**: frames 0–700, 750–1600 and 1600–4000. Lags with ≥ 20 distinct tracklets are drawn. α is fitted over the same two ranges. |
| 08 | `08_nn_inter_cluster_distance.png` | **Cluster level.** For each frame: median nearest-neighbour distance (µm) among cluster objects, then a 25-frame rolling mean; bottom panel: object count. Object sets: all TrackMate spots (the notebook's definition), TrackMate spots ≥ 1000 px², B's objects ≥ 1000 px², two-level clusters ≥ 300 and ≥ 1000 px². The notebook plotted the mean; the median is used here because the distributions are skewed. |
| 09 | `09_nn_cell_spacing.png` | **Cell level.** Same statistic for A (all LoG spots), B's LoG spots (AREA < 1000), and two-level cells (A300 and A1000). **This is a different quantity from Fig. 08.** |
| 10 | `10_objects_per_frame.png` | Linked objects per frame (11-frame rolling mean), log scale. |
| 11 | `11_speed_distributions.png` | Distribution of non-zero Δt = 5 speeds (density per log₁₀ speed) in the three windows. Trackers with < 300 samples in a window are omitted. |
| 12 | `12_stationary_edges_and_speed.png` | Share of zero-length per-edge displacements per bin, and median Δt = 5 speed (zeros included). |
| 13 | `13_early_direction_histogram.png` | Histogram of displacement direction in frames 0–300 (5° bins, count ÷ mean count). The wave axis is marked. This is a lattice/anisotropy check for the early cosine question. |

All derived tables are in `data/<tracker>/`:
* `cosine_bins_{edge,dt5}.csv`
* `hist2d_{edge,dt5}.npy` (80 time bins × 40 cos bins)
* `msd_track_relative.csv`, `msd_lag_windows.csv`
* `nn_per_frame.csv`, `counts_per_frame.csv`
* `speed_hist_*.csv`, `angle_hist_*.csv`
* `summary.json`

`data/key_numbers.json` collects the headline numbers below.

## Results
### Data volume
| tracker | spots | edges | linear tracklets (≥ 2 spots) | Δt = 5 pairs | zero-length edges |
|---|---|---|---|---|---|
| TrackMate trial_5 | 557,431 | 551,198 | 6,351 | 510,144 | **33.6%** |
| replica | 561,031 | 554,809 | 6,352 | 513,498 | 33.6% |
| A | 3,355,378 | 3,330,093 | 35,167 | 3,094,172 | 0.33% |
| B | 2,856,007 | 2,832,981 | 29,833 | 2,635,514 | 0.39% |
| two-level cells A300 | 2,543,784 | 2,521,082 | 27,869 | 2,333,312 | 0.42% |
| two-level clusters ≥ 300 | 53,051 | 52,409 | 900 | 48,801 | 4.1% |
| two-level clusters ≥ 1000 | 15,839 | 15,768 | 122 | 15,248 | 4.9% |

### 1. Mean cosine vs time (Fig. 01)
**Every tracker finds the same chemotactic episode.** Mean cos turns negative at frame ~750 and recovers by ~1600–1800.

| tracker | min mean cos, per edge (bin start) | min mean cos, Δt = 5 (bin start) | mean cos 0–700 (Δt = 5) | mean cos 750–1600 (Δt = 5) |
|---|---|---|---|---|
| TrackMate | −0.41 (1350) | **−0.60 (1350)** | 0.002 | −0.38 |
| replica | −0.41 (1350) | −0.60 (1350) | 0.002 | −0.38 |
| A | −0.36 (1000) | −0.41 (1000) | −0.005 | −0.33 |
| B | −0.36 (1000) | −0.41 (1000) | −0.005 | −0.33 |
| two-level cells A300 | −0.36 (1000) | −0.42 (1000) | −0.006 | −0.33 |
| two-level clusters ≥ 300 | −0.56 (1500) | **−0.74 (1150)** | 0.005 | −0.65 |
| two-level clusters ≥ 1000 | −0.67 (1350; n = 161) | −0.83 (1350; n = 153) | (−0.41 from only 28 samples) | −0.66 |

* **Cluster-level objects align more strongly than cells, and later.**
  * Cell-level minima: frame 1000.
  * Cluster-level minima: frames 1150–1350.
  * In frames 800–1000, cells are *more* aligned than TrackMate's spots: per edge −0.25 to −0.36 vs −0.12 to −0.25.
  * Cell alignment then fades, while aggregate centroids keep moving toward the source until ~1500.
* **Δt = 5 deepens every dip** (TrackMate −0.41 → −0.60) because it averages out sub-pixel jitter. The timing is unchanged.
* The cell-level trackers A, B and two-level cells are nearly indistinguishable until frame ~1600: in that period they track the same LoG spots outside large clusters.

### 2. The early −1 question (Figs. 02, 04, 05, 13)
**No early chemotactic signal, in any tracker or velocity definition.**

Frames 0–300, Δt = 5, fractions P(cos < −0.95) / P(cos > +0.95):

| tracker | P(cos < −0.95) / P(cos > +0.95) | n |
|---|---|---|
| TrackMate | 0.099 / 0.099 | 115k |
| A | 0.099 / 0.099 | 543k |
| B | 0.099 / 0.099 | |
| two-level cells | 0.100 / 0.099 | |
| two-level clusters ≥ 300 | 0.097 / 0.092 | 3.3k |

* The isotropic value is 0.101.
* The two-level ≥ 1000 entry (0.107 / 0.036) rests on only 28 samples. It is meaningless.
* The early "peak" at cos = −1 is the **arcsine pile-up** of an isotropic direction distribution: the density of cos θ for uniform θ diverges at ±1. It appears equally at +1.
* In the ratio-to-isotropic view (Figs. 04 and 05), frames 0–750 are flat for every tracker with enough samples. The excess at −1 and the deficit at +1 appear only in frames ~800–1600.

**Fig. 13: lattice anisotropy of per-edge LoG steps.**
* The steps prefer the pixel axes (0/±90/180°, about +15–20%) and avoid the diagonals.
* The wave axis (−151°/29°) falls near a dip. Per-edge LoG trackers therefore show P(\|cos\| > 0.95) ≈ 0.095, slightly **below** isotropic.
* At Δt = 5 the anisotropy shrinks to about ±5–10%.
* TrackMate's per-edge directions are irregular at the ±15% level, with no wave-axis preference.

### 3. MSD (Figs. 06, 07)
**Track-relative MSD** (notebook convention), α over 2–10 / 50–250 frames:

| tracker | α (2–10 frames) | α (50–250 frames) |
|---|---|---|
| TrackMate | 0.83 | 1.41 |
| replica | 0.86 | 1.41 |
| A | 1.16 | 0.88 |
| B | 1.15 | 0.95 |
| two-level cells | 1.16 | 0.74 |
| two-level clusters ≥ 300 | 0.76 | 1.72 |
| two-level clusters ≥ 1000 | 1.88 | n/a (< 50 tracklets) |

* At short lags, TrackMate's track-relative MSD is inflated by a large first step after tracklet birth. Its lag-1 value is 8.2 µm², against 2.4 µm² time-averaged, which lowers the short-lag α.
* Long lags are averages over the few long-lived tracklets (right panel of Fig. 06).

**Time-averaged lag MSD by window (Fig. 07)**, α over 2–10 / 50–250 frames:

| tracker | 0–700 | 750–1600 | 1600–4000 | MSD at τ = 50 frames (µm²), 0–700 / 750–1600 / 1600–4000 |
|---|---|---|---|---|
| TrackMate | 1.07 / 1.02 | 1.14 / **1.74** | 1.33 / 1.07 | 171 / 413 / 732 |
| A | 1.39 / 0.80 | 1.43 / **1.40** | 1.35 / 0.71 | 78 / 215 / 213 |
| B | 1.39 / 0.80 | 1.43 / 1.41 | 1.41 / 1.05 | 78 / 207 / 263 |
| two-level cells | 1.38 / 0.79 | 1.43 / 1.38 | 1.40 / 0.55 | 77 / 186 / 212 |
| two-level clusters ≥ 300 | 0.94 / n/a | 1.13 / **1.80** | 1.13 / 1.11 | 522 / 1074 / 913 |
| two-level clusters ≥ 1000 | n/a | 1.12 / n/a | 1.10 / 1.29 | – / – / 957 |

* **All trackers agree qualitatively.** Long-lag motion is near-diffusive or subdiffusive before and after the episode, and strongly superdiffusive in it (α 1.4 for cells, 1.7–1.8 for cluster objects).
* At the same lag, cluster-level objects are displaced 2–7× more than cells.
* Short-lag α ≈ 1.4 for every LoG tracker in every window. This is consistent with the 51-frame time convolution: smoothed positions look ballistic over a few frames. TrackMate's polygon centroids instead give α ≈ 1.1–1.3 there, because zero-length steps and pixel-quantised jumps add a noise floor.

### 4. Nearest-neighbour distances (Figs. 08, 09)
**Cluster level (Fig. 08).** Medians over frames of the per-frame median NN distance, in µm:

| object set | 0–700 | 750–1600 | 1600–4000 | 3500–4000 |
|---|---|---|---|---|
| TrackMate, all spots (notebook definition) | 56 | 82 | 204 | 308 |
| TrackMate spots ≥ 1000 px² | – | 396 | 639 | 648 |
| B objects ≥ 1000 px² | – | 391 | 639 | 648 |
| two-level clusters ≥ 1000 | – | 391 | 639 | 648 |
| two-level clusters ≥ 300 | 210 | 185 | 690 | 708 |

* **The answer depends on what counts as a cluster.** The TrackMate "all spots" curve grows smoothly from ~55 µm to ~300 µm. It mostly measures how the bright-cell carpet thins out.
* The ≥ 1000 px² objects are the same threshold-99 regions in TrackMate, B and two-level (the three curves coincide). They exist from frame ~1250, sit ~300–500 µm apart, and jump to ~650 µm when they coalesce into 4 aggregates at frame ~2400.
* Two-level ≥ 300 adds medium aggregates. Its count peaks at ~55 around frame 1300, where the NN distance is lowest (~170 µm).

**Cell level (Fig. 09)**, median NN spacing in µm:

| object set | 0–700 | 750–1600 | 1600–4000 | 3500–4000 |
|---|---|---|---|---|
| A | 31 | 30 | 29 | 28 |
| B LoG spots | 31 | 30 | 40 | 66 |
| two-level cells A300 | 31 | 31 | 49 | 102 |
| two-level cells A1000 | 31 | 30 | 40 | 65 |

* The free-cell spacing stays at ~30 µm until frame ~2000, although the number of free cells falls ~4× over frames 900–1600. The cells collect into streams; they don't spread out.
* A's spacing never grows, because it keeps placing dots on cluster texture.

### 5. Extras (Figs. 10–12)
**Counts (Fig. 10).** Cell-level trackers link ~4× more objects than TrackMate early (~2000 vs ~500 per frame) and ~20× late (A ~200 vs ~10).

**Speeds (Fig. 11).** Median non-zero Δt = 5 speed, µm/min:

| tracker | 0–700 | 750–1600 | 1600–4000 |
|---|---|---|---|
| TrackMate | 1.05 | 1.45 | 1.52 |
| A / B / two-level cells | 0.57 | 0.84–0.90 | 0.92–0.97 |
| two-level clusters ≥ 300 | 1.18 | 2.10 | 1.40 |
| two-level clusters ≥ 1000 | – | 3.05 | 1.06 |

These are speeds of 13-minute-averaged positions, not instantaneous speeds (see the caveats).

**Stationary edges (Fig. 12).**
* 33.6% of TrackMate edges have zero length: 40–50% before frame 700, ~15% in the episode, and 30–45% late.
* LoG-based trackers have < 0.5% zero-length edges.
* The cluster trackers' zero-length share rises after frame 2800 (static final aggregates).
* Median speed peaks in frames ~1300–2100 for every tracker.

## Surprises and inconsistencies between trackers
1. **Timing of the dip.**
   * Cell-level trackers reach their strongest alignment at frame ~1000.
   * Cluster-level objects reach theirs at frame 1150–1350, and align more strongly (−0.6 to −0.8 vs −0.4 at Δt = 5).
   * A single "chemotactic index vs time" curve therefore depends on which objects are averaged.
2. **TrackMate sits between cells and clusters.** Its spots mix bright single cells and aggregates, so its cosine, speed and MSD all fall between the cell-level and cluster-level curves.
3. **Per-edge LoG directions have a pixel-lattice anisotropy** (±15–20%, Fig. 13). It is harmless for the wave axis (it slightly lowers the ±1 tails), but any analysis along the x/y axes should use Δt ≥ 5.
4. **Cluster centroid speeds are 2–3× cell speeds** in the episode. Accretion and shape change move a cluster centroid without any cell moving that fast, so cluster "velocities" are not cell velocities.
5. **The replica is not edge-identical in MSD at short lags.** Its spot set has ~3.6k more linked spots than the exported TrackMate spots (exp 01/02: spots TrackMate dropped). This adds short tracklets and lowers the lag-1 track-relative MSD (5.6 vs 8.2 µm²). The minima and window means of the cosine agree within 0.002; single 50-frame bins differ by up to 0.016.
6. **Two-level clusters are unusable before frame ~750.**
   * ≥ 300 px² clusters flicker in the early carpet (exp 10), so their early speeds and MSD (Figs. 07, 11) describe transient blobs.
   * ≥ 1000 px² objects barely exist before frame ~1250 (≤ 2 per frame).

## Caveats
* **Time convolution.** Every frame of `highdensity_timeconvol` is about a 5×5 max filter plus a centred 51-frame box average of the raw fluorescence (exp 03 fit). Consequences:
  * Positions are low-pass filtered over ~13 min, so all velocities here are ~13-minute averages.
  * Short-lag MSD exponents (< 51 frames) are shaped by the filter.
  * Many per-edge displacements are exactly 0 for polygon-centroid detectors.
  * Δt = 5 removes jitter, but it cannot undo the smoothing. Instantaneous kinematics need c1 or a less-smoothed rendering (exp 05).
* **No ground truth.** Tracker agreement is the evidence. Exp 07/10 give synthetic-benchmark accuracy.
* **A puts dots on cluster texture.** Its spots inside aggregates are texture bumps, not trustworthy cells. A's cell-level statistics after frame ~1300 mix free cells with in-cluster texture motion (see Fig. 09).
* **Two-level cells: tracks break often.** 76–89% of cell-track ends are LOST (exp 10), so tracklets are short and the long-lag MSD rests on few, possibly biased survivors.
* **Cluster-vs-cell level mixing.**
  * TrackMate/replica spots (any size ≥ 19 px²) and B (big objects plus LoG spots) mix levels.
  * B's ≥ 1000 px² objects are < 1% of its spots, so B's kinematics are effectively cell-level.
* **Fixed wave vector.** The wave direction rotates over the movie (CLAUDE.md). A fixed ŵ understates alignment when the wave direction differs from (−0.875, −0.485).
* **Error bars.** SEMs assume independent samples. Edges of one track are strongly correlated, especially under the 51-frame smoothing. MSD α values are least-squares slopes without uncertainties.

## How to re-run
```bash
cd ~/research/dicty-wt/analysis/experiments
# one-time, if the worktree lacks the TrackMate parquet cache (gitignored):
cp -n /home/stvngo/research/dicty/experiments/_cache/trial_5_{spots,edges}.parquet _cache/
cd analysis/capture4-tracker-comparison-20261207-0020
../../.venv/bin/python compute.py --jobs 4      # ~1 min, all trackers -> data/<tracker>/ (log: logs/compute.log)
../../.venv/bin/python compute.py A             # or just one tracker
../../.venv/bin/python plots.py                 # ~1 min, figures/*.png + data/key_numbers.json
```
