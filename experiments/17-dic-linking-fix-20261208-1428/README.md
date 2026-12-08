# 17 · Fixing the long straight links (Kalman coasting) + the early-contrast check

**Date** 2026-12-08 14:28 PST · **Host** rappel · **Code** `variants.py`, `synth_link.py`, `relink_real.py` +
`run_relink.sh`, `render_all.sh`, `contrast_check.py`.
* **Shared package change:** two optional parameters in `dictytrack/akt.py`, with defaults that reproduce TrackMate
  exactly (below).
* Exp 16's detections, clusters and masks are reused unchanged, and exp 16's renderer and tracklet code are imported;
  exp 16 is not modified.

## Problems tackled (from the user's review of exp 16's videos, 2026-12-08)
1. **Jumpy linking, worst at the start.** Long straight track segments cross the screen within a frame where a cell
   should move a few pixels at most.
   * Exp 16 traced them to the Kalman stage, not gap closing (which is capped at 5 px).
   * A filter that loses its cell keeps predicting along its estimated velocity for up to `max_frame_gap` = 30 frames
     (TrackMate behaviour).
   * A detection within 5 px of that drifted prediction is then linked to the old track.
   * Links longer than 10 px: 6.2 k (31_2), 7.9 k (5_1), 14.7 k (5_2); up to 145–170 px long.
2. **Cells missed in the bright centre during the first ~150–600 frames of 5_1 and 5_2**, but not in 31_2.
   * The user suspected the high early brightness. Exp 16 ruled out sensor clipping.

## A · Linking fix
**New optional AKT parameters** (`dictytrack/akt.py`):
* `kalman_max_coast` drops a filter after N consecutive frames without a detection.
* `max_link_disp` (+ `max_link_disp_per_frame`) allows a Kalman link only if the new detection lies within
  `max_link_disp + per_frame × (missed frames)` px of the track's last *real* detection.

**Defaults are unchanged.**
* With defaults the patched code gives *identical* edges to the original: 411,281 / 411,281 edges on 5_1's first 150
  frames, 420 k detections.
* `pytest`: 10 passed.

**Variants** (`variants.py`). All have gap closing ≤ 5 px and merge/split ≤ 3 px, as exp 16:
* `trackmate` (= exp 16);
* `coast2` and `coast5`;
* `coast2_cap` and `coast5_cap`, both with a cap of 4 px + 1 px per missed frame.

### Synthetic ground truth (`runs/*-synth_link/table.md`)
Exp 03 benchmarks with Tracker A's detections, intact and with 20% of the detections deleted at random to mimic the
under-detected early frames.

| benchmark | variant | links > 10 px per 1000 | identity switches / 100 | IDF1 (tracklet) |
|---|---|---|---|---|
| early, intact | trackmate | 0.030 | 0.331 | 0.581 |
| early, intact | coast5_cap | **0** | 0.317 | 0.578 |
| early, 20% deleted | trackmate | 0.052 | 0.886 | 0.490 |
| early, 20% deleted | coast5_cap | **0** | 0.889 | **0.497** |
| full, intact | trackmate | 0.209 | 1.530 | 0.286 |
| full, intact | coast5_cap | **0** | **1.462** | 0.286 |
| full, 20% deleted | trackmate | 0.201 | 3.258 | 0.238 |
| full, 20% deleted | coast5_cap | **0** | 3.214 | **0.239** |

The fix removes every long link and keeps or improves identity accuracy. The simulated cells move smoothly, so the
synthetic benchmark has few long links to begin with; the real movies are where the effect shows.

### Real movies (`runs/*-<movie>-<variant>/link_stats.json`, `tails_f*.png`)
Exp 16's detections, re-linked; JOIN/LEAVE events and tracklets recomputed.

| movie | variant | links > 10 px | links > 30 px | median tracklet (frames) | spots on tracklets ≥ 100 frames | early speed p99 (µm/min) |
|---|---|---|---|---|---|---|
| 5_1 | trackmate | 7,861 | 1,194 | 17 | 72.0% | 13.0 |
| 5_1 | coast5 | 810 | 9 | 8 | 67.4% | 13.3 |
| 5_1 | **coast5_cap** | **0** | **0** | 8 | 67.2% | 12.5 |
| 5_2 | trackmate | 14,658 | 2,286 | 14 | 61.9% | 15.1 |
| 5_2 | **coast5_cap** | **0** | **0** | 5 | 56.0% | 14.1 |
| 31_2 | trackmate | 6,230 | 959 | 18 | 75.8% | 10.1 |
| 31_2 | **coast5_cap** | **0** | **0** | 8 | 72.2% | 9.6 |

(`coast2` / `coast2_cap`: also 0–0.3 k long links, but more fragmented, e.g. 5_2 at 54.6% on long tracklets.)

* **Visual** (`tails_f250.png`, `trackmate` vs `coast5_cap`, 5_2 frame 250): the long straight lines across the field
  are gone, and the tails are short and local.
* **Cost:** tracks break where a cell was missed for more than 5 frames, and gap closing (≤ 5 px) does not always
  rejoin them. The share of spots on long tracklets falls by 3.6–5.9 points.
* The synthetic benchmark suggests much of the lost "continuity" was wrong continuity.
* **Chosen: `coast5_cap`.** It has zero long links and the best continuity of the fixed variants.
* **Possible next step:** let gap closing scale its distance with the gap length, to rejoin more of the broken tracks.
* **Review videos:** `videos/<movie>_coast5cap_fade900.mp4`.

## B · Early-contrast check (`contrast_check.py`, `runs/*-contrast_check-*/`)
**Image-level contrast** (spread of relative darkness, all pixels; independent of what was detected), first 50 frames →
frames 400–600:

| movie | centre | periphery | background level, centre (counts) |
|---|---|---|---|
| 5_1 | 0.077 → 0.108 (**+41%**) | 0.087 → 0.108 (+25%) | 55,600 → 45,500 |
| 5_2 | 0.099 → 0.121 (**+22%**) | 0.108 → 0.123 (+14%) | 55,500 → 47,100 |
| 31_2 | 0.163 → 0.161 (flat) | 0.169 → 0.169 (flat) | 28,300 → 23,000 |

**Same cells** (tracklets alive at frames 40–60 and 370–430), relative contrast late / early:
* 5_1: **1.23** (n = 156);
* 5_2: **1.17** (n = 32);
* 31_2: 1.03 (n = 1,359).

The background falls about 15% in all three movies.

**Contrast vs local brightness** (`contrast_check.png`, middle panel):
* Within the same time window, detected cells in brighter regions have lower contrast. In 5_1 at frames 0–100, the
  median falls from 0.22 at ~31,000 counts to 0.17 at ~53,000.
* In 31_2, whose background never exceeds ~28,000, there is no such fall.
* At a fixed brightness (~40,000), contrast still rises with time: 0.197 (frames 0–100) → 0.228 (frames 600–1000).

**Conclusion.**
* The early under-detection is **mainly brightness-driven**: contrast is compressed above roughly 35–40,000 counts,
  by the camera response or the optics. This explains the bright centre, the 5_1 / 5_2 vs 31_2 difference, and the
  recovery as the movies dim.
* A **smaller time-driven part** (cells changing, e.g. settling) remains at fixed brightness.
* It is not clipping (exp 16), and not the dimming as such: all movies dim by ~15%, but only the bright ones change.
* **Possible fixes, not tested yet:**
  * a detection floor relative to each frame's own contrast (e.g. the centre's darkness spread);
  * a per-region contrast normalization.
* The user's labels (exp 16 kit; dense-carpet crops are at frame 320) can measure the miss rate and calibrate this.
