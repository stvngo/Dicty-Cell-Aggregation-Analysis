# 05 · Detector alternatives (visual survey)

**Date** 2026-12-05 16:10 PST · **Code** `look.py`, `raw_vs_conv.py`, `dictytrack/detectors.py`

## Observations (screens in `runs/*look/` and `runs/*raw_vs_conv/`)
* **Threshold 99, the trial_5 detector, finds only the brightest cells.** In a 128×128 crop of movie frame 100 it gives
  36 spots, while LoG (r = 3 px, quality > 3, smoothed intensity > 40) gives 136, close to the number of visible cells.
  In streams and clusters (movie frame 1500) threshold 99 gives *one centroid per fused cluster* (4 in the crop).
  Watershed (t60) gives 25 and LoG gives 76; some LoG spots inside mounds are texture.
* The time-convolved movies have **8×8 block artifacts**. Blob detectors need an intensity floor so they don't fire on them.
* **Time convolution smears motion.** In 5_1 and 5_2 (exp 06), moving cells show up as comet streaks, and 57% of the
  TrackMate-equivalent links in 5_1 have zero length. Velocities from time-convolved tracks are therefore low-pass
  filtered and biased toward stationary objects.
* **The raw channels differ a lot.** 5_1 raw fluorescence (uint16) has very low SNR, so the convolution is needed there.
  The original movie's **c1** (inverted brightfield-like channel, no wave) resolves individual cells sharply,
  including the small single cells around clusters that the time-convolved movie loses. Frame differences on c1 show
  real cell motion. **c1 is the natural input for per-cell tracking of the original movie.**

## Status
Quantitative ranking of the detectors is pending exp 03's synthetic ground truth.
