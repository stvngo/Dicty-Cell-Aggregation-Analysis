# 04 · Alternative linkers on identical detections

**Date** 2026-12-05 16:00 PST · **Code** `run_linker.py`, `dictytrack/linkers.py`, `dictytrack/intrinsic.py`, `dictytrack/replica.py`

## Goal
Keep the detections fixed: exp 01's exact trial_5 replica spots, AREA ≥ 19. Only the linker changes, so linking quality is
isolated. Scoring has two parts: agreement with TrackMate (`metrics.compare`, tracking time) and reference-free
descriptors (`intrinsic.describe`).

## Results (full movie unless noted; logs in `logs/`, outputs in `runs/`)
| linker | LNK F1 vs TM | tracklet IDF1 vs TM | tracklet length, median (frames) | merges / splits | longest link (px) |
|---|---|---|---|---|---|
| AKT replica, reversed time (= TrackMate) | 0.9967 | 0.9965 | 250 | 62 / 3 | 45 |
| AKT, forward (real) time | 0.9933 | 0.905 | 253 | 5 / 75 | 66 |
| AKT, forward time, gap closing ≤ 5 px | 0.9935 | 0.887 | 289 | 6 / 76 | 66 |
| laptrack LAP (link 5, gap 5 px / 2 frames, merge/split 3; same either direction) | 0.9916 | 0.844 | 183 | 1 / 1 | 5 |
| Trackastra `general_2d` greedy, reversed (frames 2000–2400 only) | 0.9816 | 0.838 | 79 | 0 / 126 | 63 |

## Findings
* **Agreement metrics hardly separate the linkers.** About 34% of links have exactly zero length, and the median link is
  0.12 px. Nearly every link is trivial, so all linkers agree with TrackMate on about 99% of links. Their differences sit in
  the hard cases: clusters, track ends, fast cells. Judging those needs ground truth (exp 03, synthetic) or visual
  adjudication.
* Time direction matters for the Kalman tracker. Forward time turns TrackMate's merges into splits (5 / 75) and changes
  tracklet identity for about 10% of detections.
* Trackastra runs on the Blackwell GPU (torch 2.15+cu132, sm_120). Zero-shot, it makes longer jumps (p99 link 8.6 px,
  against about 2 px for the others). Its pretrained models know about divisions, not merges. In reversed time, forward
  merges become "divisions" (126 here).

## Status
Waiting on exp 03's ground-truth benchmark to rank the linkers on the hard cases.
