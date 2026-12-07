# 12 · Track-level filters and a DIC / brightfield cross-check

**Date** 2026-12-07 00:40 PST · **Host** rappel · **Code** `track_filters.py` (library), `run_dic_check.py`,
`run_baselines.sh`, `synth_filters.py`. Earlier experiments are imported, never modified.

## Problems tackled
These are open problem 2 and the flicker half of problem 3 from the 2026-12-06 review.
* **Background texture becomes long-lived, stationary "cells".** In 31_2, 18% of Tracker A's tracks lasting ≥ 200
  frames never move (net displacement < 3 px). Their median life is 528 frames, 42% are present from frame 0, and they
  sit only about half as far above background as moving tracks (+12 vs +24 grey levels). The same holds for 6% of
  long tracks in Capture 4. The user observed "many cells that persist throughout the whole video (in the beginning as
  well)".
* **Flicker.** Tracks shorter than 5 frames are 43–48% of all tracks in 5_2 and 31_2, with LoG responses about 4×
  weaker than on long tracks ("a lot of cells start appearing and disappearing rapidly (noise)").
* **No way to tell a real cell from texture on real data.** There is no ground truth.

## Idea: brightfield images as an independent check
The DIC stacks (5_1, 5_2, 31_2) and Capture 4's c1 channel are brightfield-like (dark cells on a bright field). They
were acquired with the fluorescence and are **registered to it**: the DIC texture correlates with fluorescence best at
zero shift (r = 0.51 for 31_2, 0.45 for 5_1). So a spot can be tested for whether it sits on a dark object.

**Score (`track_filters.dic_score_frame`).**
1. Darkness = (local bright-field background − smoothed image) / brightfield noise. The background is the 80th
   percentile in a ~64 px window.
2. Take the maximum within ±2 px of the spot.
3. **Average over frames t−25 … t+25.** The fluorescence is a 51-frame average (exp 03), so a moving cell sits at its
   time-averaged position.

A spot is **DIC-supported** if its score exceeds the 95th percentile of random background points, taken ≥ 8 px from
any detection **in the same frame**.

**Two versions of the score were wrong and are superseded** (runs kept with `_superseded` suffixes):
1. **±2-frame average.** Moving cells looked unsupported because the instantaneous DIC cell had moved away from the
   time-averaged fluorescence position.
2. **Null threshold pooled over all frames.** Brightfield noise estimates are inflated in crowded early frames, so
   support collapsed to ~0% for every spot before frame ~700.

**What the score can and cannot say.** The replica's bright threshold-99 cells on long moving tracks reach 54–62%
support, which is about the ceiling for real cells; this is the positive control. The score cannot reach 100%: the
two modalities differ, and averaging over 51 frames blurs moving cells. So the score is a **relative** measure:
compare groups of tracks, not absolute numbers. Random background is 5% by construction.

## Results: DIC support on real movies (`runs/*-<movie>-<tracker>/summary.json`)
Share of spots on a DIC object; frames sampled every 50.

| movie (brightfield) | tracker | all spots | long moving | long stationary | flicker (< 5 frames) | removed by quality ≥ p10 |
|---|---|---|---|---|---|---|
| Capture 4 (c1) | replica | 45% | 54% | 14% | — | — |
| Capture 4 (c1) | Tracker A | **63%** | 61% | 27% | — | — |
| 5_1 (DIC) | replica | 42% | 44% | 27% | — | — |
| 5_1 (DIC) | Tracker A | **54%** | 56% | 34% | — | — |
| 5_2 (DIC) | replica | **42%** | 48% | 35% | — | — |
| 5_2 (DIC) | Tracker A | 34% | 37% | 36% | — | — |
| 31_2 (DIC) | replica | **56%** | 62% | 32% | — | — |
| 31_2 (DIC) | Tracker A | 50% | 59% | 43% | 18% | 5.5% (= background) |

* **Where the background is well behaved (Capture 4, 5_1), Tracker A's extra cells are at least as DIC-supported as
  the replica's bright cells.** Its additional detections are real cells.
* **Where the background is a problem (5_2, 31_2), Tracker A falls below the replica.** This is the failure exp 11
  targets.
* **Spots removed by a weak-signal filter are at background level (5.5%), and flicker is mostly noise (18%).**
* **Stationary long tracks are mixed.** They are less supported than moving ones, but well above background (27–43%).
  Many sit on real immobile objects: resting cells or debris. **They should be flagged, not deleted.**

**Relative detector (exp 11).** The same check scored exp 11's detectors. The combined rule (relative cutoffs AND
floor 40) reaches the replica's support on 5_2 (42%) and 31_2 (57%) and equals Tracker A on Capture 4 (65%) and 5_1
(54%). Table and windows: `../11-background-relative-detection-20261207-0018/README.md`.

## Results: filters against synthetic ground truth (`runs/*-synth_filters/table.md`)
Exp 03 benchmarks, clean and with exp 11's realistic background texture; whole tracks removed by each filter.
* **Filters are cheap and safe, but they are not the fix.** "Duration ≥ 10 + mean LoG quality ≥ 10th percentile"
  removes 15–20% of tracks but only 1–3% of spots. It cuts identity switches by about 3–6% and raises precision by
  about 1 point (full benchmark with texture: precision 0.499 → 0.505 for absolute LoG, 0.624 → 0.640 for relative).
  The recall cost is ≤ 0.01.
* **The false spots added by background texture lie on long-lived tracks**, which duration or quality filters do not
  remove. Detection-level relative cutoffs (exp 11) raise precision from 0.50 to 0.62–0.84 instead.
* **Dropping stationary tracks has almost no effect on synthetic data.** The simulated texture drifts; it is not fixed
  in place. Real data has stationary objects that DIC shows to be partly real. Keep the flag.

## Recommendation
* Apply **duration ≥ 10 and mean LoG quality (or SNR) ≥ the movie's 10th percentile** as a default track filter.
* **Flag** stationary tracks (≥ 200 frames, net < 3 px, spread < 1.5 px) in the output; do not delete them.
* Use DIC/c1 support as the real-data acceptance check for detector changes.
