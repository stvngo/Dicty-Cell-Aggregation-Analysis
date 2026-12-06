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

## Caveats
* **5_2 brightens late in the movie.** At frame 3999 the median intensity is 94 and 38% of pixels exceed 99. A fixed
  threshold of 99 then segments background, which explains its many merges and long links. That segment needs a
  per-frame (normalized) threshold.
* Movie **31_2** has no time-convolved version. Making one needs the convolution kernel used for the others (unknown;
  exp 03 estimates it from temporal autocorrelation). Ask the user.
* All format checks passed: 4000 × 512 × 512; raw uint16; time-convolved uint8 with PackBits compression.
