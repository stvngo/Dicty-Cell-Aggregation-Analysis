# 09 · Review videos (tracks over every frame)

**Date** 2026-12-06 · **Code** `render_video.py`, `render_new_AB.sh`

These videos are for human review by eye. Each MP4 shows all 4000 frames in **real (forward) time**, upscaled 2×
(1024×1024) at 60 fps, so each is about 67 s long.
* Every link is drawn onto a persistent trail layer at the frame where it ends. **By the last frame, every trajectory is
  drawn in full.**
* Dots mark spots in the current frame that belong to a track.
* There is one colour per track (connected component of the link graph). A merge or split joins two branches into one
  component, so they share a colour.
* The header shows the movie, the tracker, the frame number and the elapsed time.

| file | movie | tracks |
|---|---|---|
| `highdensity_0_TrackMate_trial5_reference.mp4` | highdensity_timeconvol | TrackMate (Fiji) trial_5 CSVs, the reference |
| `highdensity_1_replica.mp4` | highdensity_timeconvol | native TrackMate replica (exp 01 + 02, run `sw_m3`) |
| `highdensity_2_trackerA_LoG.mp4` | highdensity_timeconvol | Tracker A: LoG r = 3 + Kalman with gap closing (exp 07/08) |
| `highdensity_3_trackerB_hybrid.mp4` | highdensity_timeconvol | Tracker B: threshold-99 clusters ≥ 1000 px + LoG + Kalman with gap closing |
| `5_1_1_replica.mp4`, `5_2_1_replica.mp4` | 5_1 / 5_2 time-convolved | native TrackMate replica (exp 06) |
| `5_1_2_trackerA_LoG.mp4`, `5_2_2_trackerA_LoG.mp4` | 5_1 / 5_2 | Tracker A, **parameters not validated on these movies** |
| `5_1_3_trackerB_hybrid.mp4`, `5_2_3_trackerB_hybrid.mp4` | 5_1 / 5_2 | Tracker B, **parameters not validated on these movies** |

Videos live in `videos/` (DVC-tracked). They are also in the private HF dataset `stvngo/dicty-aggregation-tracking`
under `videos/`.

Rendering takes about 4.5 min per video for 0.55 M links on 2 cores. It is incremental: each link is drawn exactly once.
