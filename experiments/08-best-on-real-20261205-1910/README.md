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

## Caveats
* Real data has no ground truth. The real-data evidence is the visual comparison plus consistency of the science signal.
  The quantitative "beats" claim rests on exp 07.
* Velocities from any tracker on the time-convolved movie are averaged over its 51-frame window (exp 03). For true
  instantaneous kinematics, track c1 (exp 05) or a less-smoothed rendering.
