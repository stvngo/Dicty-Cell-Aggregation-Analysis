# 03 · Synthetic benchmark with known ground truth

**Date** 2026-12-05 15:52 PST · **Host** rappel · **Code** `dictytrack/synth.py`, `dictytrack/synth_stats.py`,
`dictytrack/gt_metrics.py` (+ `dictytrack/tests/test_gt_metrics.py`), and in this folder `calibrate_real.py`,
`generate.py`, `compare_real.py`, `baselines.py`, `pipeline.py`, `run_all.sh`

## Goal
The trial_5 reference (TrackMate threshold 99 + AKT) is not ground truth. To decide whether a new tracker "beats"
TrackMate, we need movies that look like `highdensity_timeconvol.tif` but where every cell's identity and position are
known. Then we need cell-level metrics that score any tracker output (spots + edges) against them.

## What I did
1. **Calibration targets from the real movie** (`calibrate_real.py`, run `runs/20261205-160419-real_stats/`):
   * intensity percentiles and a visible-cell estimate (local maxima above 40 after σ = 1.5 px smoothing), every 50 frames;
   * threshold-99 replica spots per frame, AREA quantiles, and per-edge displacement of the exp 02 replica tracks
     (forward time), in bins of 100 frames;
   * temporal autocorrelation of pixels.
2. **Time-convolution kernel.** The raw c0 stack of Capture 4 isn't on rappel. Movie 5_1, however, has both the raw
   stack and a `5_1_time_convolution.tif` export, and its pixel temporal ACF matches Capture 4's timeconvol
   (lag 20: 0.854 vs 0.850, lag 50: 0.463 vs 0.449, frames 0–500). I correlated the export with candidate
   kernels applied to the raw stack (`kernel_fit.csv`):
   * **5×5 spatial max filter + centred 51-frame temporal box mean: r = 0.976 (best).**
   * Box 41: 0.974. Gaussian σ = 15: 0.974. A mean filter in place of the max filter: ≤ 0.944. No spatial filter: ≤ 0.81.
   * The max filter explains the flat-topped square blobs of the real movie.

   A 51-frame (12.75 min) window means a moving cell becomes a dim smear. Only slow or clustered cells pass threshold 99.
3. **Simulator** (`dictytrack/synth.py`; the docstring has the full model):
   * **Agents.** Persistent random walk (OU velocity), and chemotactic drift toward the top-right while streaming.
     * Aggregation: attraction to 12 small sites first, then to 5 final centres (which may lie outside the view).
     * Lateral density following plus velocity alignment, which forms streams. Crowding slowdown.
     * Soft repulsion and adhesion, with Jacobi-averaged sub-steps.
     * 6% "loner" cells that never aggregate.
     * Cells enter and leave the 512² view through a 48 px margin.
   * **Rendering.**
     * Anisotropic Gaussian cells, elongated along their motion, with lognormal amplitudes. A third of the cells are
       intrinsically below 99.
     * Out-of-focus haze, background, blur, and noise. A travelling dark cAMP band.
     * Then the fitted max5 + box51 kernel, soft saturation, and uint8.
   * **Ground truth.** It is written **per frame** (CELL_ID, FRAME, X, Y, X_OBS, Y_OBS, RADIUS, AMP, BRIGHTNESS, VIS,
     PEAK_SOLO, SPEED, N_NEIGH, N_NEIGH10, LONER, I_OBS).
     * `X_OBS, Y_OBS` is the cell position averaged over the 51-frame window. This is where its blob is centred, and
       the metrics use it.
     * `PEAK_SOLO` estimates the grey level an isolated copy of the cell would reach, including motion smear.
     * `label_frame()` renders an owner/count label image of one frame on demand. It isn't stored (500 MB per movie).
   * **Presets.**
     * `full`: 1000 frames covering single cells → streams → clusters, time-compressed about 4× relative to the real
       4000 frames. Phase midpoints are at frames 220 and 560.
     * `early`: 600 frames of the dense single-cell carpet only (real frames 0–900).
4. **Calibration loop** (`compare_real.py`): 12 iterations of real-vs-synthetic statistics and screenshots. I stopped
   once frames looked plausibly similar and the statistics were in range. Along the way I fixed a simulator bug:
   stiff explicit-Euler repulsion in jammed mounds made raw cell speeds jitter.
   Sub-stepping with Jacobi averaging plus a crowd slowdown fixed it. Raw speed p99 is now 0.83 / 0.84 / 0.39 px/frame
   in the three phases (mean raw speed was 1.9 px/frame before the fix).
5. **Metrics** (`dictytrack/gt_metrics.py`; definitions in the module docstring), with 7 unit tests on hand-made
   cases: perfect tracking, merge into a cluster spot and split, identity swap, missed detection with and without gap
   closing, a false-positive spot with crowding/dim splits, area-based coverage, and velocity error.
   * **Coverage.** A spot covers a cell if d ≤ max(3 px, √(AREA/π) + 1.5). Each cell is assigned to the covering spot
     with the smallest d/R. One spot may cover many cells.
   * **Link accuracy.** A pair of the same cell in consecutive frames counts as correct when the tracker has the edge
     between the cell's spots. Cluster-to-cluster edges count.
   * **Gap pairs.** Gap-bridged pairs count as correct when the later spot is reachable through forward edges.
   * **FOLLOW_tracklet.** Fraction of a cell's lifetime spent on its majority tracklet (tracklet = linear chain, cut
     at merges and splits).
   * **IDF1_tracklet.** Strict one-to-one IDF1.
   * **Velocity error** at Δt = 1 and 5 along the tracker's chains.
6. **Baselines** (`baselines.py`, run `runs/20261205-181553-baselines/`):
   * the exact TrackMate threshold detector at 60, 80 and 99 → AREA ≥ 19 → AKT replica (gap closing off,
     merge/split 3 px);
   * threshold 99 also tracked on the time-reversed stack (as trial_5 was) and converted back.

## Calibration evidence (bench_full_s0; figures in `figures/`)
![frames](figures/frames_vs_real.png)
![crops](figures/crops_vs_real.png)
![early](figures/early_frames_vs_real.png)
![stats](figures/stats_vs_real.png)

Synthetic frames are mapped to real time piecewise-linearly: phase 1 → real 0–1000, streaming → 1000–2200,
clusters → 2200–4000.

| stage (real frames / synthetic frames) | early 0–900 / 0–197 | stream 1100–2000 / 249–502 | cluster 2200–4000 / 560–999 |
|---|---|---|---|
| thr-99 spots / frame, real vs synth | 407 vs 448 | 104 vs 125 | 12 vs 31 |
| spot AREA p50, real vs synth (px²) | 52 vs 55 | 168 vs 169 | 116 vs 458 |
| spot AREA p90, real vs synth (px²) | 156 vs 166 | 1057 vs 1169 | 3711 vs 1994 |
| per-edge displacement p50, real vs synth (px/frame) | 0.097 vs 0.113 | 0.199 vs 0.238 | 0.038 vs 0.160 |
| per-edge displacement p90, real vs synth (px/frame) | 0.38 vs 0.39 | 0.65 vs 0.63 | 0.24 vs 0.38 |
| fraction of pixels > 99, real vs synth | 0.131 vs 0.146 | 0.134 vs 0.181 | 0.062 vs 0.107 |
| visible cells (maxima > 40), real vs synth | 1085 vs 933 | 446 vs 362 | 159 vs 144 |
| intensity p50 / p95, real | 46 / 135 | 20 / 142 | 10 / 130 |
| intensity p50 / p95, synth | 45 / 134 | 25 / 150 | 10 / 169 |
| true cells in view (synthetic only) | 2542 | 2889 | 3031 |

* Pixel ACF in frames 0–500: real 0.998 / 0.849 / 0.449 at lags 1 / 20 / 50; synthetic 0.998 / 0.875 / 0.491.
* The `early` preset over real 0–900 gives 475 spots/frame, displacement p50 0.105, frac > 99 0.142, 995 visible
  cells, and intensity p50 / p95 of 46 / 133 (`runs/*-bench_early_s0/calib/`).
* About 34% of cells are intrinsically dimmer than 99, and 55% are below 99 once motion smear is included (PEAK_SOLO).
* **Raw cell speeds are slow.** p50 is 0.15 / 0.22 / 0.09 px/frame, i.e. 2.2 / 3.3 / 1.3 µm/min, per phase. They had
  to be this slow to match the real time-convolved per-edge displacements: at ~10 µm/min with minute-scale
  persistence, early cells would smear into streaks that the real movie doesn't show. The timeconvol movie only
  constrains the diffusivity v²τ and the drift, not the raw speed itself.

## Baselines (`runs/20261205-181553-baselines/results.csv`; full per-phase tables in `table.md` there)
**bench_full_s0, all 1000 frames.** 2.88 M cell-frames, 3310 cells. 8% are isolated: no other cell within 6 px.

| metric | thr 60 | thr 80 | thr 99 | thr 99 reversed |
|---|---|---|---|---|
| spots | 122,413 | 147,593 | 152,014 | 152,014 |
| DET recall (cell-frames covered) | **0.651** | 0.641 | 0.616 | 0.616 |
| recall, dim (PEAK_SOLO < 99) | **0.611** | 0.562 | 0.515 | 0.515 |
| recall, isolated cells | **0.508** | 0.356 | 0.224 | 0.224 |
| spot precision | 0.993 | 0.998 | 0.998 | 0.998 |
| cells per covering spot | 15.4 | 12.5 | 11.7 | 11.7 |
| LNK acc (detected t and t+1) | 0.966 | 0.974 | **0.980** | 0.980 |
| LNK acc, gap pairs | 0.533 | 0.632 | 0.698 | **0.707** |
| LNK follow, all pairs | **0.620** | 0.616 | 0.597 | 0.597 |
| edge precision | 0.992 | 0.997 | 0.998 | 0.998 |
| FOLLOW_tracklet | 0.224 | 0.248 | 0.260 | **0.264** |
| switches / 100 pairs | 3.43 | 2.62 | **1.97** | 1.97 |
| IDF1_tracklet (strict 1:1) | 0.077 | 0.093 | 0.095 | 0.095 |
| VEL5 median error (px/frame) | 0.080 | 0.074 | **0.069** | 0.069 |
| VEL5 median speed ratio, tracker / true | 0.85 | 0.91 | 0.93 | 0.93 |

**Single-cell regime.** `bench_early_s0` has 600 frames, 1.51 M cell-frames and 39% isolated cells. The `full` movie's
phase 1 (frames 0–220) behaves the same way.

| metric | thr 60 | thr 80 | thr 99 |
|---|---|---|---|
| DET recall | **0.683** | 0.569 | 0.407 |
| recall, dim | **0.562** | 0.316 | 0.164 |
| cells per spot | 4.04 | 2.74 | 2.16 |
| LNK acc (detected) | 0.953 | 0.980 | **0.989** |
| LNK follow, all pairs | **0.633** | 0.546 | 0.394 |
| FOLLOW_tracklet | 0.203 | **0.250** | 0.227 |
| IDF1_tracklet | 0.223 | **0.272** | 0.253 |
| switches / 100 pairs | 4.72 | 2.05 | **1.14** |
| VEL5 median error | 0.089 | 0.077 | **0.070** |

## Findings
* **TrackMate at threshold 99 sees only ~41–44% of cell-frames in the single-cell regime**, and 16–22% of dim cells.
  Spots are clean (precision ≥ 0.998), and once a cell is detected in two consecutive frames AKT links it correctly 99%
  of the time. Detection is the bottleneck, not linking.
* **Lowering the threshold trades detection for cluster load and identity.**
  * At 60, single-cell-phase recall rises to 0.68 (dim cells 0.56).
  * But blobs merge (4 cells per spot vs 2.2), so switches quadruple and gap-pair linking drops from 0.75 to 0.46.
  * FOLLOW and IDF1 peak at 80. FOLLOW_tracklet stays ≤ 0.41 for every threshold and phase.
* In the stream and cluster phases, one spot covers 13–70 cells. Cell-level identity (IDF1 ≈ 0.02–0.08) is essentially
  impossible with a blob tracker there. That ceiling is what a cell-resolving tracker would have to beat.
* Velocities measured along tracks have a median error of 0.07 px/frame at Δt = 5, against true observed speeds of
  0.07–0.2 px/frame. The error is comparable to the signal in the single-cell phase. There, the mean tracker speed is
  1.5–1.8× the true mean, although the median per-pair ratio is 0.83–0.96. The excess comes from a tail of centroid
  jumps as neighbouring blobs touch and separate.
* Tracking on the time-reversed stack changes almost nothing (FOLLOW 0.264 vs 0.260; gap pairs 0.707 vs 0.698).

## Realism gap (honest caveats)
* **Time compression.** The `full` movie packs 4000 real frames' worth of aggregation into 1000. Late mounds are still
  forming at the end, with stream arms and some migration. As a result:
  * cluster-phase displacement is p50 0.16 vs 0.04 px/frame (real);
  * there are 31 vs 12 spots/frame;
  * mounds are smaller (AREA p90 ≈ 2000 vs 3700 px²), saturated, and untextured. Real mounds have a bright rim and
    internal texture.
* **Streams.** Synthetic streams are thinner and more fragmented ("fern-like") than the real thick, worm-like bands.
  The early carpet has slightly fewer visible maxima (933 vs 1085).
* **Kernel.** It was fitted on movie 5_1 and transferred, based on matching ACFs. It was not fitted on Capture 4's own
  raw c0.
* **Motion.** Raw speeds and the motility model are inferred through the time convolution, so they are not identifiable
  (see above). There is no real cell shape change, division, or 3D stacking: mounds are 2D overlaps.
* **Metric approximations.** Coverage uses each spot's equivalent disc, which under-counts the tips of elongated
  streams. "Clustered" (another cell within 6 px) covers 61% of cells even in the carpet, because the real carpet is
  that dense.
* Only seed 0 of each preset has been run, so there are no error bars yet.

## How to run (on rappel, from `experiments/`)
```bash
cd 03-synthetic-benchmark-20261205-1552
../.venv/bin/python calibrate_real.py                            # real-movie targets (+ kernel fit on 5_1)
../.venv/bin/python generate.py --preset full --seed 0           # -> runs/<ts>-synth_full_s0/{movie.npy,movie.tif,gt.parquet,params.json}
../.venv/bin/python generate.py --preset early --set density=0.008 n_frames=400 --tag my_variant
../.venv/bin/python compare_real.py runs/<ts>-synth_full_s0      # calib/ screenshots + table vs real
../.venv/bin/python baselines.py runs/<bench1> runs/<bench2> --thresholds 60 80 99 --reverse99
./run_all.sh                                                     # everything above for the two final benchmarks (~15 min)
cd .. && .venv/bin/python -m pytest dictytrack/tests/test_gt_metrics.py
```
Score any tracker output directory with `spots.parquet` and `edges.parquet` (forward time, movie frame numbering):
```python
from dictytrack.gt_metrics import score_dir, score, GTParams
gt = pd.read_parquet("03-synthetic-benchmark-20261205-1552/runs/20261205-181234-bench_full_s0/gt.parquet")
res = score_dir(gt, "path/to/tracker_out")                 # whole movie
res = score_dir(gt, "path/to/tracker_out", frames=(0, 220)) # single-cell phase only
```
Python API: `synth.generate(synth.preset("full", seed=1))` returns `(movie, gt, sim)`.

## Files
* `dictytrack/synth.py`: simulator, renderer, ground truth, `label_frame`, presets.
* `dictytrack/synth_stats.py`: image and track statistics shared by real and synthetic movies.
* `dictytrack/gt_metrics.py`: cell-level scoring. `dictytrack/tests/test_gt_metrics.py`: unit tests.
* `calibrate_real.py`, `compare_real.py`, `generate.py`, `baselines.py`, `pipeline.py` (baseline runner and loader),
  `run_all.sh`.
* `figures/`: calibration screenshots of the final benchmarks.
* `logs/`: `calibrate_real.log`, `run_all.log`.
* `runs/` (DVC, not git):
  * `20261205-160419-real_stats`
  * `20261205-181234-bench_full_s0` and `20261205-181424-bench_early_s0`: movie.npy/tif, gt.parquet, and `calib/`
    containing the thr-99 tracking and figures
  * `20261205-181553-baselines`: per-config spots/edges, results.csv, table.md

Superseded calibration iterations (it1–it12) were deleted.
