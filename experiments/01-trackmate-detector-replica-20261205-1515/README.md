# 01 · TrackMate threshold-detector replica

**Date** 2026-12-05 15:15 PST · **Host** rappel · **Code** `dictytrack/trackmate_detector.py`, `dictytrack/java/ImageJSimplify.java`

## Goal
Reproduce TrackMate's **ThresholdDetector** spots for trial_5 (`highdensity_timeconvol.tif`, threshold 99, tracked on the
time-reversed stack) exactly, in native Python.

## What I did
1. `calibrate.py`: grid over time direction × `>`/`>=` × 4/8-connectivity × threshold {98, 99, 100}, scoring the
   fraction of reference spots that have a connected component of the same pixel count nearby.
   * Forward time scored ~0%. **Reversed time** (movie frame = 3999 − f) gave the only signal, which confirms the reversal.
   * Raw component pixel counts matched only ~17%. That fits QUALITY being measured on the *simplified polygon*, not on the component.
2. Read the TrackMate (`trackmate-sc/TrackMate@bce6e7c`) and ImageJ sources and **ported them line by line**:
   * `MaskUtils.maskToPolygons` (ImageJ ThresholdToSelection outline tracer, holes ignored)
   * `Roi.getInterpolatedPolygon(2 px)` and `lineCircleIntersection`
   * TrackMate's Douglas–Peucker (ε = 0.5)
   * `PolygonRoi` float32 base and rounding (`floor(x + 0.5)` after subtracting the float bounds)
   * the −0.5 px shift
   * `SpotRoi` shoelace centroid; RADIUS = √(area/π)
3. `check_exact.py` then `detect_all.py` on all 4000 frames, keeping spots with AREA ≥ 19, the smallest reference area
   (RADIUS ≥ 2.459). This is TrackMate's spot filter.

## Results
| version | reference spots reproduced exactly (x, y, AREA) |
|---|---|
| naive pixel centroid | 17% (pixel counts) |
| polygon port | 99.3% (7 sample frames) |
| + "shift every left-border object by −1" hack | 98.9% (all frames). The hack is wrong for 57% of border objects |
| **+ Java border pass** | **557,430 / 557,431 (99.9998%)** |

* Runtime: 46 s for 4000 frames on 16 processes, including one JVM call for about 3k border objects.
* QUALITY matches for 96.7% of spots. My pixel-in-polygon rule for ImageJ's `getStatistics().area` is approximate.
  This doesn't affect tracking, which uses positions only.
* We detect **4,436 more spots (AREA ≥ 19) than the reference contains**. Exp 02 shows they are linked into tracks
  that TrackMate's export does not contain. Ten track IDs are missing from `highdensity_tracks.csv`
  (145, 576, 1324, 1668, 1675, 1802, 2136, 2952, 4035, 4064), so these were most likely removed after tracking.

## What didn't work / gotchas
* **Objects touching x = 0 or y = 0.** ImageJ's resampling puts vertices at about ±1e-17 there. The *sign* then decides
  whether `floor()` moves the whole polygon by 1 px. Java's `Math.atan2` (fdlibm) differs from glibc's in the last bit,
  e.g. `atan2(-2, -6.1e-17)` gives −1.5707963267948968 in Java and −1.5707963267948966 in Python.
  * A Python port can't decide these cases. They are re-evaluated by `ImageJSimplify.java`, run with the system
    Java 17 (`java File.java`, no compilation step).
  * A blanket shift rule was wrong for 57% of border objects.
* The TIFF is PackBits-compressed, so `tifffile.memmap` fails. The whole stack (1 GB) is read into memory instead.

## Outputs (DVC-tracked, `runs/`)
* `runs/20261205-152739-detect_all/spots_all.parquet`: all 759,832 components with position, AREA, QUALITY and RADIUS,
  in TrackMate (reversed) frame numbering. **This run is the input of exp 02.**
* `runs/*-calibrate/variants.csv`: threshold, connectivity and time-direction grid.
