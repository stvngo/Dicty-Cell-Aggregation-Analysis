# 08 · Recommended trackers on the real movie

**Date** 2026-12-05 19:10 PST · **Code** `run_real.py` · **Input** `highdensity_timeconvol.tif`, forward time

Trackers A (`log_r3_q3 + aktgap`) and B (`hybrid99_log_big1000 + aktgap`) from exp 07, compared with TrackMate trial_5.

| | TrackMate trial_5 | A: LoG + aktgap | B: hybrid + aktgap |
|---|---|---|---|
| spots (4000 frames) | 557 k | **3.36 M** (6×) | 2.86 M |
| tracklets | 6,351 | 35,167 | 29,833 |
| tracklet length, median per detection (frames) | 250 | 217 | 231 |
| zero-length links | 34% | 0.3% | 0.4% |
| link length p50 / p99 (px) | 0.117 / 2.03 | 0.058 / 1.28 | 0.057 / 1.18 |
| runtime (detect + link) | n/a (Fiji) | 36 s + 164 s | 51 s + 116 s |

## What the screenshots show (`runs/*/tails_mf*.png`: TrackMate left, ours right, 40-frame tails)
* **Movie frame 900 (single cells):** TrackMate follows about 30 bright blobs in the crop; A follows nearly every visible
  cell, with short smooth tails.
* **Movie frame 1300 (clusters forming):** TrackMate has one centroid per cluster. B keeps cluster spots and also follows
  the dim single cells between clusters.
* The small **squares** in the time-convolved movie are dim cells passed through the 5×5 max filter of the
  "time convolution" (exp 03 kernel fit). They are not compression blocks.

## Science check: wave alignment (`runs/*/cosine_vs_time.png` / `.csv`)
Mean cos(v, wave) with velocities over Δt = 5 frames, in 50-frame bins:

| | TrackMate | A (LoG) |
|---|---|---|
| frames 0–500 | 0.006 | 0.003 |
| minimum (mean cosine) | −0.59 at frame ~1200 | −0.41 at frame ~1000 |
| velocity samples per bin (median) | 1.1 k | 21 k |
| median speed, frames 800–1500 (px/frame) | 0.116 | 0.072 |

* **Both trackers recover the same chemotactic episode** (frames ~750–1600), so the signal is robust to the tracker.
* TrackMate's dip is deeper because it follows bright cluster centroids, which move more coherently and faster. A
  averages over all cells, including dim and slower ones.
* After frame 2000, A's curve is much less noisy because it has about 20× more samples.
* **No early bias toward −1** in the mean for either tracker.

## New movies: 5_1, 5_2, 31_2 (`--movie <name> --no-ref`)
Trackers A and B were also run on the new time-convolved movies (5_1/5_2 on 2026-12-06 00:47–00:50, 31_2 on 2026-12-06
22:11). **Parameters are not validated there**: there is no reference or ground truth. The `cosine_vs_time` plots in these runs
use Capture 4's wave direction and are not meaningful for other movies.

| movie | tracker | frames | spots | tracklets | median tracklet length (frames) | merges / splits | link p50 / p99 / max (px) | detect + link |
|---|---|---|---|---|---|---|---|---|
| 5_1 | A | 4000 | 4.27 M | 27,674 | 548 | 3,154 / 2,292 | 0.050 / 0.90 / 120 | 68 s + 426 s |
| 5_1 | B | 4000 | 4.01 M | 24,225 | 621 | 2,085 / 1,422 | 0.049 / 0.78 / 120 | 105 s + 375 s |
| 5_2 | A | 4000 | 7.36 M | 74,794 | 217 | 9,607 / 4,633 | 0.104 / 2.40 / 160 | 71 s + 565 s |
| 5_2 | B | 4000 | 6.37 M | 64,978 | 229 | 7,244 / 3,639 | 0.091 / 2.23 / 160 | 106 s + 488 s |
| 31_2 | A | 2964 | 4.05 M | 35,701 | 435 | 2,811 / 1,577 | 0.070 / 1.41 / 139 | 28 s + 195 s |
| 31_2 | B | 2964 | 3.91 M | 34,784 | 453 | 2,540 / 1,378 | 0.070 / 1.41 / 139 | 47 s + 192 s |

* **5_2:** the background brightens above 99 after frame ~3100 (exp 10), so late 5_2 tracks are background for every
  tracker.
* **31_2: LoG also picks up background texture.** 31_2's background stays at a median of ~39, right at the LoG
  intensity floor of 40. In Capture 4 the background darkens to 11–19 as cells clear. Fraction of A's spots whose
  smoothed intensity is within 15 grey levels of the frame's median:

  | | frame 500 | frame 1500 | frame 2900 |
  |---|---|---|---|
  | 31_2 | 33% | 29% | **65%** |
  | Capture 4 | 30% | 0% | 0% |

  (Early frames of both are a dense carpet, where that is expected.) Late single-cell counts and tracks in 31_2 are
  inflated. A floor set relative to each frame's background (e.g. median + k·MAD) would fix it and should be checked
  against the synthetic benchmark.

## Caveats
* Real data has no ground truth. The real-data evidence is the visual comparison plus consistency of the science signal.
  The quantitative "beats" claim rests on exp 07.
* Velocities from any tracker on the time-convolved movie are averaged over its 51-frame window (exp 03). For true
  instantaneous kinematics, track c1 (exp 05) or a less-smoothed rendering.
