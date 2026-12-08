# 13 · Temporal background: detecting, or vetoing, what does not change over time

**Date** 2026-12-07 02:00 PST · **Host** rappel · **Code** `temporal_bg.py` (library), `run_real.py`, `synth_eval.py`,
`veto_estimate.py`, `synth_veto.py`, `look_veto.py`, `textures.py`. Earlier experiments are imported, never modified.

## Problem tackled
This is open direction 1 from the 2026-12-07 review.
* **Background texture survives exp 11.** The combined rule (relative cutoffs AND floor 40) fixes raised, smooth
  backgrounds. Fixed texture still makes LoG peaks that pass a *spatial* noise test:
  * long-lived stationary "cells" (exp 12);
  * a regular grid of spots over 5_2 after the background brightens (frame ~2350 onward).
* **Idea.** Texture is fixed in place, while cells move and change. Each pixel's temporal median over a long window
  (W = 301 frames ≈ 75 min, sampled every 10 frames, anchored every 25) estimates the *static* scene. Detect on, or
  test against, the residual `image − temporal median`.

## Step 1: detecting on the temporal residual (`runs/*-synth`, `runs/*-real-*`)
Same LoG and cutoffs as exp 11 (k_snr 1.5, k_contrast 1.0), applied to the residual.

**Synthetic data** (exp 03 benchmarks; cell-level ground truth). A *static* texture condition is new here: a fixed
noise field plus fixed bright specks (`textures.py`). The simulator previously had only drifting texture.

| condition | metric | Tracker A (absolute) | exp 11 combined | temporal residual |
|---|---|---|---|---|
| early, clean | recall | 0.704 | 0.557 | **0.379** |
| early, clean | IDF1 | 0.581 | 0.533 | **0.250** |
| full, static texture | precision | 0.477 | 0.669 | **0.948** |
| full, static texture | recall | 0.506 | 0.449 | 0.321 |

**It removes static texture, but it loses about a third to a half of the cells.** In the dense early carpet the
75-minute median *is* the cells, and cells that barely move subtract themselves away.

**Real movies** (exp 12's DIC check, now run into this experiment's `runs/*-<movie>-temporalbg_*`):

| movie | overall DIC support | exp 11 combined | long stationary tracks |
|---|---|---|---|
| Capture 4 | 51% | 65% | 5% |
| 5_1 | 47% | 54% | 27% |
| 5_2 | **44%** | 42% | 48% |
| 31_2 | 53% | 57% | 22% |

It helps only 5_2, and only slightly. As a detector it is not an improvement.

## Step 2: the temporal contrast as a veto on exp 11's spots (`runs/*-veto_estimate`, `runs/*-synth_veto`)
Keep exp 11's detections and drop a spot only if it does not stand out *over time*. Temporal contrast is
G_t = (smoothed residual at the spot) / (lower-tail spread of the residual). Real data was scored post hoc on exp 12's
DIC-sampled frames.

**Real movies: share of kept spots that are DIC-supported, and spots per frame**

| movie, frames | no veto | G_t ≥ 1 | G_t ≥ 2 |
|---|---|---|---|
| Capture 4, all | 65% (656) | 74% (454) | 82% (344) |
| Capture 4, 0–1250 (dense carpet) | 48% (1218) | 60% (735) | 70% (437) |
| 5_1, all | 54% (834) | 62% (570) | 73% (401) |
| 5_2, 0–2400 | 52% (1152) | 62% (758) | 73% (501) |
| 5_2, 2400–3100 | 36% (839) | 51% (424) | 72% (240) |
| 5_2, 3100–4000 | 19% (1157) | 27% (400) | 75% (70) |
| 31_2, all | 57% (940) | 67% (581) | 77% (389) |

**Synthetic data: the veto mostly removes real cells.**

| condition | metric | no veto | G_t ≥ 0.5 | G_t ≥ 1 | G_t ≥ 2 |
|---|---|---|---|---|---|
| early, clean | recall | 0.557 | 0.397 | 0.281 | 0.136 |
| early, clean | precision | 0.991 | 0.990 | 0.988 | 0.983 |
| full, drifting texture | precision | 0.843 | 0.838 | 0.914 | 0.970 |
| full, static texture | precision | 0.669 | 0.808 | **0.941** | 0.957 |
| full, static texture | recall | 0.449 | 0.368 | 0.333 | 0.267 |

**Visual check** (`runs/*-look_veto/veto_*.png`; kept = green circles, vetoed = red crosses, on the fluorescence and
the brightfield image of the same frame):
* **Capture 4, frame 525.** Many vetoed spots sit on visible dim fluorescent cells. In the dense carpet the veto
  throws away cells that look just like the kept ones.
* **5_2, frame 3525.** The combined rule still lays a near-regular grid over the texture. G_t ≥ 1 vetoes 663 and keeps
  486, but many of the kept spots are still texture; only about 15 bright cells are actually present. G_t ≥ 2 leaves 70
  per frame, 75% DIC-supported.
* **Cells that stay put are vetoed**, because they are part of their own temporal median.

## Conclusions
* **The temporal background is not a general fix.** Higher DIC support on real data comes mostly from keeping fewer,
  brighter, moving cells. The synthetic data shows the cost: recall halves while precision stays flat on clean and
  drifting backgrounds.
* **It works where the texture is truly static**: synthetic static texture, precision 0.67 → 0.94.
* **Recommended use:** as a veto (G_t ≥ 2) **only on segments known to be texture-dominated**, such as 5_2 after about
  frame 2400. Accept that immobile cells are lost there.
* **Late 5_2 is still not solved by fluorescence.** See exp 14 for a brightfield detector that does see the sparse
  late cells.

## Runs and housekeeping
* `runs/*-real-<movie>-W301_snr1.5_c1/`: residual detections + AKT (Tracker A's linker), forward time.
* `runs/*-<movie>-temporalbg_W301_snr1.5_c1/`: exp 12's DIC check of those tracks.
  * The first runs wrote these into exp 12's `runs/` and `logs/`. They were moved here, the logs as
    `logs/dic_check_*`, and exp 12 is unchanged.
  * `run_real.py` now redirects the DIC check's run directory into this experiment.
* `runs/*-synth` (step 1), `runs/*-veto_estimate` (step 2, real), `runs/*-synth_veto` (step 2, synthetic),
  `runs/*-look_veto` (images).
* `runs/20261207-134249-synth_duplicate_from_import/` is an accidental duplicate.
  * `synth_veto.py` imported `static_texture` from `synth_eval.py`, which re-ran the whole evaluation. The results are
    identical to `20261207-130151-synth`, a reproducibility check by accident.
  * `static_texture` now lives in `textures.py`.
