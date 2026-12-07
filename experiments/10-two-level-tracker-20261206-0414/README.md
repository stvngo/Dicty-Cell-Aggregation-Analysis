# 10 · Two-level tracker: clusters as single objects, cells outside them, explicit JOIN / LEAVE events

**Date** 2026-12-06 04:14 PST · **Host** rappel · **Code** `two_level.py` (library), `run_real.py`, `run_synthetic.py`,
`render_two_level.py`. Earlier experiments and the shared `dictytrack/` package are only imported, never modified.

## Context: why this experiment
While reviewing the exp 09 videos, the user noticed that the trackers treat aggregated cells differently:

> In ImageJ, when we track the cells, we keep the contours of the cells and their centroids are where we track it. ...
> In the original tracking results, the big cells only had one tracking and a singular id. [With the new trackers]
> even the big cells have many dots inside it.

What each tracker does:

| tracker | spot = | a large aggregate looks like |
|---|---|---|
| TrackMate trial_5 / native replica (exp 01–02) | one connected region > 99, contour polygon, tracked at its centroid | **one object, one ID** |
| Tracker A: LoG (exp 07–08) | a local intensity peak about the size of one cell (r ≈ 3 px), no contour | **many dots**, one per bright texture bump |
| Tracker B: hybrid (exp 07–08) | regions ≥ 1000 px² as one object, LoG elsewhere | one object if ≥ 1000 px²; medium aggregates (≈ 200–1000 px²) still many dots |

The dots inside an aggregate are partly real cells: a mound is made of many cells. But exp 07 showed that **no
tracker keeps cell identity inside clusters** (IDF1 ≤ 0.18 on the synthetic ground truth). Those dots are texture
features, not trustworthy cells. On the other side, the TrackMate representation **loses the single cells** (exp 05/07)
and hides aggregation events. When a cell joins a cluster its track simply ends, and trial_5 recorded only 3 merges in
real time.

**Goal:** keep the best of both, as the user suggested:
1. aggregates are single objects with a TrackMate-identical contour, centroid and persistent ID;
2. individual cells are tracked outside aggregates;
3. a cell entering or leaving an aggregate is an explicit, time-stamped event.

## Method (`two_level.py`)
**Level 1: clusters.**
* Connected components of `img > 99` (4-connected, as TrackMate) with **≥ `cluster_min_area` pixels** are clusters.
* Each cluster's contour, centroid and area come from the exp 01 port of TrackMate's detector: ImageJ outline,
  2 px resampling, Douglas–Peucker, ImageJ rounding. On the real movie, cluster objects coincide exactly with
  TrackMate's own spots (see Results).
* Clusters are linked between consecutive frames by **mask overlap** (overlap ÷ smaller area ≥ 0.2). This handles large,
  deforming objects better than centroid distance, and it yields merges (two parents) and splits (two children) directly.
* **Persistent cluster IDs:** a child takes the ID of its largest parent. The other parents are recorded as
  `CLUSTER_MERGE` (absorbed). Extra children of a split get new IDs (`CLUSTER_SPLIT`). Clusters also have
  `CLUSTER_BIRTH` and `CLUSTER_DEATH` events.
* Lineages shorter than 20 frames are flagged **transient** (`PERSISTENT = False`).

**Level 2: cells.**
* LoG spots (r 3 px, quality > 3, smoothed intensity > 40: Tracker A's detector) are kept **only outside cluster masks**
  dilated by 2 px.
* They are linked with the AKT port plus gap closing (Tracker A's linker: 5 px Kalman/initial radius, gap closing
  ≤ 5 px / 30 frames, merge/split 3 px).

**Events.**
* Every cell-track **end** is classified as one of:
  * **JOIN**: within 4 px of a cluster mask (beyond the 2 px margin) in frames t … t+3; records the cluster ID;
  * `EXIT_FOV`: near the image border;
  * `MOVIE_END`;
  * `LOST`: none of the above.
* Every **start** is classified the same way: **LEAVE** (came out of a cluster) / `ENTER_FOV` / `MOVIE_START` / `APPEAR`.
* Events are written to `events.parquet` with columns EVENT, FRAME, FROM, TO, DIST, CELL_SPOT_ID and
  CLUSTER_PERSISTENT.

**Outputs per run:**
* `clusters.parquet`: FRAME, CL, CLUSTER_ID, POSITION_X/Y, AREA, N_PIXELS, POLY_X/POLY_Y contour, PERSISTENT;
* `cluster_edges.parquet`;
* `cells.parquet` (with CELL_TRACK_ID) and `cell_edges.parquet`;
* `events.parquet`;
* `labels.npz` (per-frame cluster label stack).

All in real (forward) time, with pixel centres at integers.

## Results

### Synthetic ground truth (`runs/20261206-042127-synthetic/table.md`)
Exp 03 benchmarks; same `gt_metrics` code as exp 07. The TrackMate / A / B rows are rescored from exp 07's saved outputs.

**`bench_full_s0`, whole movie** (single cells → streams → clusters):

| tracker | recall | spot precision | cells/spot | link acc. | lifetime followed | switches /100 links | IDF1 | vel. cov. | vel. err. |
|---|---|---|---|---|---|---|---|---|---|
| TrackMate replica | 0.616 | 0.998 | 11.7 | 0.980 | 0.260 | 1.97 | 0.095 | 0.553 | 0.069 |
| A: LoG + aktgap | 0.469 | 0.970 | 1.76 | 0.987 | 0.228 | 1.53 | **0.286** | 0.433 | **0.052** |
| B: hybrid ≥ 1000 + aktgap | 0.653 | 0.964 | 3.09 | 0.980 | 0.275 | 2.11 | 0.255 | 0.587 | 0.057 |
| **two-level, clusters ≥ 300 px** | **0.685** | 0.960 | 3.81 | **0.995** | 0.285 | 2.04 | 0.234 | **0.663** | 0.067 |
| **two-level, clusters ≥ 1000 px** | 0.651 | 0.964 | 3.10 | 0.994 | **0.293** | **1.15** | 0.255 | 0.626 | 0.066 |

**Per phase, two-level ≥ 1000 px vs TrackMate:**

| phase | IDF1 | switches /100 links | link acc. | lifetime followed | vel. coverage |
|---|---|---|---|---|---|
| single cells | 0.67 vs 0.28 | 0.40 vs 1.27 | 0.997 vs 0.988 | | |
| streams | 0.24 vs 0.08 | 1.79 vs 2.44 | | 0.333 vs 0.340 | |
| clusters | 0.083 vs 0.019 | 1.06 vs 1.87 | 0.997 vs 0.981 | 0.42 vs 0.39 | 0.675 vs 0.642 |

Single-cell velocity error is 0.030 vs 0.071 px/frame. In the dense single-cell `bench_early_s0`, the two-level tracker
equals Tracker A (no clusters form).

**JOIN events are real** (`join_validation.csv`):
* The true cell behind a JOIN is inside a cluster 5 frames later for **89–93%** of JOINs (≥ 300 px: 0.887 on
  `bench_full`, 0.919 on `bench_early`; ≥ 1000 px: 0.932).
* Only **0.2–0.9%** of LOST ends were in fact cells entering a cluster, so missed joins are rare.

**Joins as events, not links.** Adding JOIN/LEAVE as graph edges (`+joinlinks` rows) makes every join a merge point.
Identity switches rise from about 1–2 to about 7 per 100 links, and lifetime followed drops. Joins are therefore
recorded as events and the two levels stay separate graphs.

### Real movie (`highdensity_timeconvol`, forward time; `runs/*-timeconvol_A300`, `runs/*-timeconvol_A1000`)
| | clusters ≥ 300 px | clusters ≥ 1000 px |
|---|---|---|
| runtime | 2.5 min | 2.6 min |
| cluster objects / lineages (≥ 20 frames) | 53,051 / 822 (271) | 15,839 / 102 (37) |
| TrackMate spots of that size identical to a cluster object (same centroid) | **97.5%** of 52,928 | **96.4%** of 15,985 |
| cell spots / cell tracks | 2.54 M / 19,319 | 2.84 M / 19,113 |
| JOIN / LEAVE events | 4,578 / 3,905 | 1,808 / 1,484 |
| cluster MERGE / SPLIT | 114 / 66 | 20 / 11 |
| cell-track ends: JOIN / LOST / exit field / movie end | 22% / 76% / 2% / 0.2% | 9% / 89% / 2% / 0.3% |
| JOIN/LEAVE involving a persistent cluster | 91.5% | 91.1% |
| "touch-and-go" LEAVE (≤ 10 frames, ≤ 5 px after a JOIN into the same cluster) | 0.4% | 0.5% |

The remaining 2.5–3.6% of TrackMate spots not matched exactly are expected:
* their QUALITY (simplified-polygon pixel count) sits near the size cut-off, while the cut-off here uses the
  component's pixel count;
* this module skips exp 01's Java pass for border objects.

`events_vs_time.png`: JOINs rise from frame ~800 and peak at 1100–1400, while cells stream into aggregates. LEAVEs
follow the same curve at a lower level. Cluster merges peak around frame 1450. The cluster count peaks at about 55
around frame 1300 and then falls as the clusters coalesce. This matches the chemotactic episode seen in exp 08's
cosine curve.

### New movies 5_1, 5_2 and 31_2 (`runs/*-{5_1,5_2,31_2}_timeconvol_A{300,1000}`, `run_new_movies.sh`, `../scripts/run_31_2.sh`)
Same parameters as the original movie. **Not validated** on these movies: there is no reference or ground truth for them.

| movie, cut-off | runtime | cluster objects / lineages (persistent) | cell spots / tracks | JOIN / LEAVE | cluster MERGE / SPLIT | track ends JOIN / LOST | touch-and-go |
|---|---|---|---|---|---|---|---|
| 5_1, ≥ 300 | 10.8 min | 20,337 / 460 (146) | 3.88 M / 17,708 | 1,684 / 1,405 | 131 / 108 | 9% / 88% | 0.4% |
| 5_1, ≥ 1000 | 11.4 min | 5,454 / 71 (24) | 4.00 M / 17,760 | 1,014 / 822 | 33 / 26 | 6% / 92% | 0.2% |
| 5_2, ≥ 300 | 5.4 min | 24,722 / 1,543 (213) | 6.21 M / 44,101 | 6,688 / 5,258 | 782 / 745 | 14% / 80% | 0.3% |
| 5_2, ≥ 1000 | 5.7 min | 4,961 / 140 (38) | 6.36 M / 44,068 | 5,555 / 4,146 | 66 / 61 | 12% / 83% | 0.6% |
| 31_2, ≥ 300 | 3.3 min | 13,924 / 209 (93) | 3.83 M / 27,460 | 1,320 / 930 | 69 / 44 | 5% / 91% | 0.2% |
| 31_2, ≥ 1000 | 3.8 min | 3,708 / 35 (16) | 3.91 M / 27,509 | 825 / 523 | 4 / 6 | 3% / 93% | 0.4% |

What the videos show:
* **5_1** (comet-like streaks from the time convolution): there are few aggregates, and cell tracks break even more
  often (88–92% LOST).
* **5_2, around frame 2000:** the bright **streams connect into branching networks**. At threshold 99, each network is
  one "cluster", so in 5_2 a cluster can be a whole stream network rather than a compact mound. Cells moving along a
  stream register as JOINs onto it.
* **5_2, late frames: background brightening.** The largest "cluster" covers more than 10% of the field from frame ~3130
  and more than 25% from frame ~3350. That cluster is background above 99 (`5_2_two_level_*` around frame 3900).
  **Treat 5_2 after frame ~3100 as unreliable** until thresholds are normalised per frame.
* **31_2** (2964 frames, added 2026-12-06) is a lower-density movie.
    * Mostly sparse single cells. Streams and clusters form only late (frame ~2500 on), at the top-right and bottom-left.
    * Few cluster events: 69 merges / 44 splits at ≥ 300 px.
    * Its background stays at ~39, at the LoG intensity floor, so in late frames many cell dots sit on background
      texture (65% of LoG spots within 15 grey levels of background at frame 2900; exp 08). The cluster level is
      unaffected, but late cell tracks and the LOST fraction (91–93%) are inflated.

### Screens and videos
* `runs/*/panel_mf*.png`: contours with cluster IDs (dotted = transient), cell tails, and white rings for JOINs.
* `videos/{highdensity,5_1,5_2,31_2}_two_level_A{300,1000}_fade900.mp4`: cluster contours with ID labels every frame,
  cell trails fading over 900 frames (225 min; replaced the first 300-frame set), JOIN (white) / LEAVE (yellow) rings
  for 20 frames. Mirrored on the private HF dataset under `videos_two_level/`.

## Recommendation
* **`cluster_min_area = 300`** matches the user's view that an aggregate is one object. Medium aggregates are single
  contour objects instead of clouds of dots. It also gives the highest recall and velocity coverage.
* **`cluster_min_area = 1000`** keeps more single-cell identity in streams and has the fewest identity switches of all
  trackers (1.15 per 100 links on `bench_full`).
* Both keep TrackMate's exact cluster representation and add the single cells and explicit join/leave events.

## Limitations / what didn't work
* **Cell tracks break often.** About 76–89% of cell-track ends are LOST: dim cells drop out of LoG detection for longer
  than gap closing bridges (5 px). The video shows these as short tracks. Lowering the LoG quality threshold or using
  appearance features would help.
* **Transient clusters in the dense early carpet.** In frames 0–500, touching bright cells briefly cross 300 px and
  split again, so lineages are short (median 8–9 frames). These clusters are flagged `PERSISTENT = False`, and events
  involving them have `CLUSTER_PERSISTENT = False` (about 9% of JOIN/LEAVE). Hysteresis on the size threshold would
  reduce this.
* **Fan-shaped tails.** Some cell tracks alternate between two neighbouring LoG spots, which shows up as fans in the
  panels. This is the same identity flicker as Tracker A.
* **JOIN events are not ground-truth validated on real data.** Only the synthetic benchmark validates them. The
  cluster threshold of 99 is TrackMate's and was not tuned. On 5_2, which brightens late, it would need per-frame
  normalisation.
* **The LoG intensity floor (40) is absolute.** On movies with a bright background (31_2) it admits background texture.
  A floor relative to each frame's background is the next fix.

## How to run
```bash
cd experiments/10-two-level-tracker-20261206-0414
../.venv/bin/python run_real.py timeconvol --min-area 300        # ~2.5 min, writes runs/<ts>-timeconvol_A300/
../.venv/bin/python run_synthetic.py --min-areas 300 1000         # ~25 min, scores against exp 03 ground truth
../.venv/bin/python render_two_level.py timeconvol runs/<run> videos/out.mp4 --fade 300
../.venv/bin/python churn.py runs/<run> 10                         # touch-and-go statistic
```
