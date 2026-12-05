# Tracking experiments

The goal is a **native (Python) tracker that reproduces, then beats, the TrackMate Advanced Kalman Tracker (AKT)
pipeline** behind trial_5. It is then applied to the new movies (5_1, 5_2, 31_2). The reference is the trial_5 TrackMate
output, which is good but **not ground truth**. "Beats" is therefore judged with evidence that doesn't depend on it
(see the experiments below).

## Where things live
* **Compute and data:** `rappel:~/research/dicty` (this clone, branch `experiments/tracking`). Nothing large goes on the laptop.
* **Code:** `experiments/dictytrack/`, a shared package.
  * `io.py`: loading.
  * `trackmate_detector.py`: exact TrackMate detector.
  * `akt.py`: AKT port.
  * `metrics.py`: comparison against a reference graph.
  * `viz.py`: screenshots.
  * `run.py`: run directories and provenance.
* **Environment:** `uv` (`experiments/pyproject.toml` + `uv.lock`, Python 3.12). Run `cd experiments && uv sync`.
  Tests: `uv run pytest`.
* **Data and outputs:** DVC.
  * `data/raw.dvc` (movies) and `results/trial_5.dvc` (TrackMate CSVs).
  * `experiments/<exp>/runs.dvc` for each experiment's outputs.
  * Remote `rappel-store` = `rappel:~/research/dicty-dvc-store`.
  * Raw movies and CSVs are mirrored to a private Hugging Face dataset (see below).
* **Every experiment** has its own folder `NN-name-YYYYMMDD-HHMM/` containing:
  * a `README.md`: goal, what was done, what worked and what didn't, results;
  * its scripts;
  * `runs/<timestamp>-<tag>/` with `summary.json` (provenance: git commit, args, host), logs, parquet outputs and screenshots.

## Index
| # | experiment | status | headline |
|---|---|---|---|
| 01 | [TrackMate threshold-detector replica](01-trackmate-detector-replica-20261205-1515/README.md) | done | 557,430 / 557,431 reference spots reproduced exactly (46 s for 4000 frames) |
| 02 | [Advanced Kalman Tracker replica](02-akt-replica-20261205-1540/README.md) | done | edge recall 99.994%, precision 99.996%, splits 3/3, tracklet IDF1 0.9965; inferred settings: gap closing off, merge/split 3 px |

## Conventions
* Frames: `trial_5` CSVs and every replica output use **TrackMate's frame numbering on the time-reversed stack**
  (movie frame = 3999 − FRAME). `load_reference(time="forward", n_frames=4000)` converts to real time, swapping
  source and target.
* Coordinates are pixels, with x to the right and y down. Pixel centres are at integers (TrackMate convention).

## Hugging Face
A private dataset (raw TIFFs plus TrackMate CSVs) is uploaded with `experiments/scripts/hf_upload.py` once
`hf auth login` has been run on rappel.
