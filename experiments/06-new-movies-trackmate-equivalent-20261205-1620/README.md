# 06 · New movies: TrackMate-equivalent tracking

**Date** 2026-12-05 16:20 PST · **Code** `run_movie.py`

The validated replica pipeline (exp 01 detector at threshold 99, AREA ≥ 19; exp 02 AKT settings; time-reversed stack, as
for trial_5) applied to the new time-convolved movies. Outputs are in `runs/<movie>_thr99/`:
* `spots.parquet` and `edges.parquet` in tracking (reversed) time;
* `spots_forward.csv` and `edges_forward.csv` in real movie time;
* `summary.json`;
* `full_f*.png` screenshots.

| movie | frames | spots | tracklets | median tracklet length (frames) | zero-length links | merges / splits | longest link (px) | detect + track time |
|---|---|---|---|---|---|---|---|---|
| 5_1_time_convolution | 4000 | 1.11 M | 7,350 | 618 | 57% | 45 / 3 | 31 | 91 s + 46 s |
| 5_2_time_convolution | 4000 | 1.16 M | 17,205 | 306 | 43% | 330 / 68 | 146 | 163 s + 51 s |
| 31_2_time_convolution (added 2026-12-06) | **2964** | 0.69 M | 3,754 | 865 | 56% | 20 / 0 | 20 | 83 s + 32 s |

## Caveats
* **5_2 brightens late in the movie.** At frame 3999 the median intensity is 94 and 38% of pixels exceed 99. A fixed
  threshold of 99 then segments background, which explains its many merges and long links. That segment needs a
  per-frame (normalized) threshold.
* **31_2** (time-convolved version received 2026-12-06; run via `../scripts/run_31_2.sh`) is shorter: its raw, DIC and
  time-convolved stacks all have **2964 frames** (~12.4 h). Its brightness is stable: median intensity 36–58, and 5–8% of
  pixels above 99 throughout. It is a lower-density movie, with sparse single cells for most of it and streams forming
  late, so the replica tracks only about 230 objects per frame.
* All format checks passed: 512 × 512 frames (4000 for 5_1/5_2, 2964 for 31_2); raw uint16; time-convolved uint8 with
  PackBits compression.
