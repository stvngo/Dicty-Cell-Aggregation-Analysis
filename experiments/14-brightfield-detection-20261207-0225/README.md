# 14 · Detecting and tracking cells in the brightfield (DIC) channel

**Date** 2026-12-07 02:25 PST · **Host** rappel · **Code** `brightfield_detect.py` (library), `look.py` (visual
tuning), `run_real.py`. Earlier experiments are imported, never modified.

## Problems tackled
This is open direction 2 from the 2026-12-07 review.
* **Every tracker so far detects on the time-convolved fluorescence.** That is a 5×5 max plus a 51-frame box
  (exp 03), so positions are ~13-minute averages, and speeds and MSD are low-pass filtered.
* **The fluorescence background fails in places**: late 5_2 brightens and turns textured (exp 11, exp 13), and
  exp 13's veto did not rescue it.
* **The brightfield images are a separate signal.** They are instantaneous and sharp, they have no fluorescence
  background, and they are registered to the fluorescence (exp 12: the correlation peaks at zero shift). Cells there
  are dark objects on a bright field.

## Detector (`brightfield_detect.py`)
1. **Darkness map.** d = (local bright background − smoothed image) / noise. The background is the 80th percentile in
   a ~64 px window; the noise is the lower-tail spread of d. Frames t−1…t+1 (45 s) are averaged first.
2. **Multi-scale LoG.** Scale-normalised LoG of d over radii 2–4 px, with peaks in both space and scale, because cell
   size differs between movies (~2 px in 5_1, ~3 px in 31_2).
3. **Cutoffs.** Keep a peak if LoG ≥ 2.5 × LoG noise and darkness ≥ 1.5.
4. **Sub-pixel position.** Refined by a quadratic fit of the LoG response.
5. **Linking.** Same as Tracker A: AKT with gap closing ≤ 5 px and merge/split 3 px.

**Tuning was visual** (`runs/*-look/`). On DIC crops, a single radius of 3 at SNR 3 marked only 44 objects in a
128 px crop of 5_1 at frame 300. The multi-scale setting (SNR 2.5, darkness 1.5) marks 191 there and hits nearly every
dark blob. SNR 2 / darkness 1 adds a few blobs and some field texture.

**Capture 4 is not usable here.** Its c1 channel is not a true brightfield image: cells appear as bright rings or
mottled texture (`look_c1_f*.png`). This detector therefore **cannot be scored against trial_5**. It runs only on
5_1, 5_2 and 31_2.

## Results (`runs/*-<movie>/summary.json`, `agreement.csv`, `speeds.csv`)
**Agreement with the fluorescence trackers.** A match is any detection within 4 px in the same frame; frames are
sampled every 50.

| movie | frames | DIC objects / frame | exp 11 combined / frame | DIC object near a fluor. spot | fluor. spot near a DIC object |
|---|---|---|---|---|---|
| 31_2 | 0–988 | 2779 | 1231 | 40% | 87% |
| 31_2 | 988–1976 | 1623 | 765 | 45% | 90% |
| 31_2 | 1976–2964 | 1520 | 828 | 41% | 69% |
| 5_1 | 0–1333 | 2447 | 1409 | 45% | 75% |
| 5_1 | 1333–2666 | 1448 | 865 | 54% | 87% |
| 5_1 | 2666–4000 | 791 | 232 | 23% | 80% |
| 5_2 | 0–1333 | 1373 | 1379 | 52% | 53% |
| 5_2 | 1333–2666 | 1218 | 821 | 51% | 74% |
| 5_2 | 2666–4000 | 630 | 1105 | 43% | **25%** |

* **75–90% of the fluorescence spots sit on a DIC object** wherever the fluorescence background is well behaved.
* **In late 5_2 only 25% do.** This is independent confirmation that exp 11's late-5_2 spots are mostly texture.
* **The DIC detector finds 2–3× more objects than the fluorescence.** About half have no fluorescence partner. They
  are either cells the fluorescence misses (dim, or merged by the 5×5 max) or non-cell dark objects such as debris
  and scratches.
* Averaging DIC positions over ±25 frames, to match the fluorescence's time window, barely changes agreement.

**Speeds** (5-frame displacement, µm/min; median, with the 90th percentile in brackets):

| movie | frames | DIC tracks | exp 11 combined | replica (thr 99) |
|---|---|---|---|---|
| 31_2 | 0–988 | 1.28 (3.3) | 0.29 (0.8) | 0.40 (1.4) |
| 31_2 | 1976–2964 | 1.35 (8.2) | 0.93 (3.0) | 1.53 (5.5) |
| 5_1 | 0–1333 | 1.45 (4.1) | 0.42 (1.2) | 0.58 (1.8) |
| 5_1 | 1333–2666 | 1.92 (6.6) | 0.81 (2.5) | 0.99 (2.9) |
| 5_2 | 1333–2666 | 2.93 (9.2) | 1.00 (3.1) | 1.22 (4.1) |

* **DIC speeds are 2–4× the fluorescence speeds in the early and middle windows.** Late in 31_2 the replica's few
  bright, clustered spots are about as fast as the DIC median. The gap is expected: averaging positions over 51 frames removes most
  short-time motion. So **speeds and MSD from the time-convolved movies are strongly damped.**
* **The DIC speeds are mostly real motion, not jitter.**
  * The median 1-frame step is 0.13–0.21 px, which bounds localization jitter.
  * The median 5-frame displacement is ~0.43 px in 31_2, about 3.3× the 1-frame step.
  * Pure jitter would give a ratio of ~1; ballistic motion would give 5.
* The fastest decile grows over the movie, from about 3 to 8 µm/min, consistent with streaming.

**Visual check** (`tails_mf*.png`: DIC image with 40-frame track tails):
* **31_2, frame 741.** Nearly every dark blob has a dot; tails are short and wiggly.
* **5_1, frame 2000.** Tracks run along the streams. Inside dense streams there are some jumps between objects, and
  cluster bodies carry several dots each. That is the cluster problem exp 10 solves for fluorescence, not yet here.
* **5_2, frame 3000.** The sparse late cells are detected cleanly, which is exactly where fluorescence fails. A
  couple of tracks wander through empty background.

## Conclusions
* **The DIC detector is a usable, independent cell detector for 5_1, 5_2 and 31_2.** It is the only one so far that
  handles late 5_2.
* **It gives the instantaneous kinematics that the time-convolved fluorescence cannot.** Use it for speed, MSD and
  chemotaxis analyses on the new movies, with fluorescence as the cAMP readout.
* **Open points.**
  * No ground truth for DIC, and Capture 4 has no DIC.
  * The excess DIC objects need classifying (cells vs debris).
  * Clusters need the two-level treatment.
  * A fluorescence + DIC fusion (for example, accept a fluorescence spot only if a DIC object is near, in
    texture-dominated segments) is a natural next experiment.

## Runs and housekeeping
* `runs/*-<movie>_timeconvol/` hold spots/edges in forward time (DIC tracks), `agreement.csv`, `speeds.csv`,
  `tails_mf*.png` and `summary.json`.
* `runs/*_intpos_superseded/` is the first version, which used **integer** peak positions.
  * Every 5-frame displacement was then 0 or ≥ 1 px, so the median speed came out as exactly 2.985 µm/min
    (1 px / 5 frames) in every window. It was replaced by sub-pixel refinement.
  * Its `logs/real_*` files were overwritten by the rerun; the run folders are kept.
* `runs/*-look/` are three visual tuning passes. The last one (`20261207-130723-look`) holds the chosen settings.
